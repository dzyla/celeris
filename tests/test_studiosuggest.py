# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio command line's suggestions (web/studiosuggest.js, run with node): every built-in recipe is a command the
command line runs (web/studiocmd.js through test_studiocmd's stand-in for the page), plain words find their commands,
the scene decides what is offered, the model learns the user's sequences and words, and its stored form stays small.
The page's list itself (web/studio.js: #cmdsug) is drawn from these functions."""
import json
import re
import os
import subprocess

import pytest

from test_studiocmd import CTX, NODE, WEB

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"

pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def node(body, data=None):
    src = CTX + "const G = require(process.argv[3]);\n" \
        f"const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n(async () => {{ const out = await (async () => {{ {body} }})(); " \
        "process.stdout.write(JSON.stringify(out)); })();"
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "studiocmd.js"), os.path.join(WEB, "lightpad.js"),
                        os.path.join(WEB, "studiosuggest.js")], input=json.dumps(data or {}), capture_output=True,
                       text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# a scene of two models (#2 with an alignment) and a map (#3), with ligands, waters, glycans and a selection: every recipe is offered
INFO = """const info = (o) => Object.assign({objects: [{type: 'model'}, {type: 'model', alignment: 'kin'}, {type: 'map'}, {type: 'placement'}],
  kinds: new Set(['protein', 'ligand', 'water', 'sugar', 'ion', 'nucleic']), selection: true, raytrace: true, interface: true, prev: ''}, o || {});"""


def test_every_recipe_runs():
    got = node(INFO + """
      const lines = G.suggest('', G.empty(), info(), 999).map(s => s.line);
      const out = [];
      for (const r of G.RECIPES) {
        if (r.arg) continue;
        const line = r.line.replace(/\\{map\\}/g, '#3').replace(/\\{aln\\}/g, '#2'), sp = scene(), calls = [];
        const c = ctxOf(sp, calls); c.selectOp = (op, a) => { calls.push(['selectOp', op, a]); return 'selection ' + op; };
        try { out.push([line, 'ok', await C.run(line, c)]); } catch (e) { out.push([line, 'err', e.message]); }
      }
      return {out, offered: lines.length, recipes: G.RECIPES.length};""")
    bad = [x for x in got["out"] if x[0] != "ok" and x[1] != "ok"]
    assert not bad, bad
    assert got["offered"] >= got["recipes"] - 1          # (the scene meets every `when`; open's line is offered too)


def test_plain_words_find_commands():
    got = node(INFO + """
      const top = (q, o) => G.suggest(q, G.empty(), info(o), 3).map(s => s.line);
      return {white: top('white background'), sticks: top('show the ligand as sticks'),
        sticksNoLig: top('show the ligand as sticks', {kinds: new Set(['protein'])}),
        elec: top('electrostatics'), mesh: top('map mesh'), meshNoMap: top('map mesh', {objects: [{type: 'model'}]}),
        png: top('export a high res picture'), goodsell: top('make it look like goodsell'),
        prefix: top('col'), why: G.suggest('white background', G.empty(), info(), 1)[0].why,
        specks: top('add glowing specks'), dust: top('floating dust'), shafts: top('light shafts')};""")
    assert got["white"][0] == "set bgColor white"
    assert {"show ligand atoms", "style ligand stick"} & set(got["sticks"][:2]), got["sticks"]
    assert not any("ligand" in x for x in got["sticksNoLig"]), got["sticksNoLig"]       # (no ligand in that scene)
    assert got["elec"][0] == "coulombic" and got["goodsell"][0] == "palette goodsell"
    assert got["mesh"][0] == "volume #3 style mesh" and not any("volume" in x for x in got["meshNoMap"])
    assert got["png"][0].startswith("save figure.png width")
    assert all(x.startswith("col") for x in got["prefix"]) and got["prefix"]
    assert got["why"] == 'matches "white background"'
    # (studio-specks: the path tracer's specks and haze in plain words)
    assert got["specks"][0].startswith("graphics specks glow") and got["dust"][0] == "graphics specks on", got
    assert got["shafts"][0] == "graphics haze on", got


def test_learns_sequences_and_words():
    got = node(INFO + """
      const m = G.empty(); let prev = '';
      for (let k = 0; k < 3; k++) for (const l of ['open 7A4M', 'color /A red', 'graphics quality ultra']) {
        G.learn(m, l, info({prev}), null); prev = l; }
      const after = G.suggest('', m, info({prev: 'color /B red'}), 3);
      const before = G.suggest('make it crisp', m, info(), 3).map(s => s.line);
      G.learn(m, 'graphics quality ultra', info(), 'make it crisp');
      const learned = G.suggest('crisp', m, info(), 3).map(s => s.line);
      const keys = [G.keyOf('color /A red'), G.keyOf('colour #2/B red'), G.keyOf('volume {map} sdLevel 3')];
      return {after: after.map(s => [s.line, s.why]), before, learned, keys, n: m.n};""")
    assert got["after"][0] == ["graphics quality ultra", "often after color"], got["after"]   # (the user's own sequence)
    assert "graphics quality ultra" not in got["before"]
    assert got["learned"][0] == "graphics quality ultra"         # a word typed before accepting it now finds it
    assert got["keys"] == ["color * red", "color * red", "volume * sdlevel 3"]
    assert got["n"] == 10


def test_scene_and_empty_line():
    got = node(INFO + """
      const fresh = G.suggest('', G.empty(), info({objects: [], kinds: new Set(), selection: false, raytrace: false}), 3);
      const loaded = G.suggest('', G.empty(), info({selection: false}), 5).map(s => s.line);
      const justRun = G.suggest('', G.empty(), info({prev: 'lighting full'}), 10).map(s => s.line);
      return {fresh: fresh.map(s => [s.line, s.arg]), loaded, justRun};""")
    assert got["fresh"][0] == ["open ", True]                     # an empty scene: open first, to be completed
    assert "open " not in got["loaded"][:2]
    assert not any(x.startswith("select within") or "sel " in x for x in got["loaded"])   # (nothing is selected)
    assert "lighting full" not in got["justRun"]


def test_prune_keeps_the_model_small():
    got = node(INFO + """
      const m = G.empty(); let prev = '';
      for (let k = 0; k < 400; k++) { const l = 'turn y ' + k; G.learn(m, l, info({prev}), 'spin ' + k); prev = l; }
      for (let k = 0; k < 5; k++) G.learn(m, 'lighting full', info({prev}), null);
      G.prune(m, 50);
      return {n: Object.keys(m.uni).length, lines: Object.keys(m.lines).length, keep: 'lighting full' in m.uni,
        size: JSON.stringify(m).length};""")
    assert got["n"] == got["lines"] == 50 and got["keep"]
    assert got["size"] < 40000


def test_suggestions_on_the_page(tmp_path):
    """The Studio page (web/studio.js #cmdsug): plain words typed in the command line list their commands; Enter runs
    the line as typed (refused, the best suggestion named), Tab puts the best into the line and Enter runs it; the model
    learns it in this browser's storage (the words with it), and an empty line offers what usually comes next."""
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
    items = "() => [...document.querySelectorAll('#cmdsug .sg code')].map(e => e.textContent)"
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            pg.set_default_timeout(120000)          # (a software-rendered page on a shared runner is several times slower)
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            pg.click("#cmd")
            pg.keyboard.type("white background")
            pg.wait_for_function("() => !document.querySelector('#cmdsug').hidden")
            assert pg.evaluate(items)[0] == "set bgColor white"
            # Enter runs the line typed: plain words that are no command are refused, the suggestion named, never run
            # for it (studio-p0a: before, Enter put the suggestion into the line and a second Enter ran it)
            pg.keyboard.press("Enter")
            pg.wait_for_function("() => [...document.querySelectorAll('#cmdlog .bad')].some(e => e.textContent.includes('unknown command'))")
            said = pg.evaluate("() => [...document.querySelectorAll('#cmdlog .bad')].pop().textContent")
            assert "set bgColor white" in said and pg.input_value("#cmd") == "", said
            assert pg.evaluate("() => window.celerisStudio.lastResult.status") == "refused"
            pg.evaluate("() => { document.getElementById('cmdlog').innerHTML = ''; }")
            # Tab takes the best suggestion into the line, Enter runs it
            pg.keyboard.type("white background")
            pg.wait_for_function("() => !document.querySelector('#cmdsug').hidden")
            pg.keyboard.press("Tab")
            assert pg.input_value("#cmd") == "set bgColor white"      # (into the line, not run yet)
            pg.keyboard.press("Enter")
            pg.wait_for_function("() => { const r = window.celerisStudio.lastResult; return r && r.line === 'set bgColor white'; }")
            bad = pg.evaluate("() => [...document.querySelectorAll('#cmdlog .bad')].map(e => e.textContent)")
            assert not bad, bad
            m = pg.evaluate("() => JSON.parse(localStorage.getItem('celeris-studio-suggest-v1'))")
            assert m["uni"].get("set bgcolor white") == 1 and m["phrase"]["white"]["set bgcolor white"] == 1
            # an empty line: what usually comes next; ArrowDown picks, Escape closes
            pg.fill("#cmd", "")
            pg.keyboard.type(" ")
            pg.keyboard.press("Backspace")
            pg.wait_for_function("() => !document.querySelector('#cmdsug').hidden")
            first = pg.evaluate(items)[0]
            pg.keyboard.press("ArrowDown")
            assert pg.evaluate("() => document.querySelector('#cmdsug .sg.on code').textContent") == first
            pg.keyboard.press("Escape")
            assert pg.evaluate("() => document.querySelector('#cmdsug').hidden")
            # a command's usage: typing its name shows the syntax and examples; an example goes into the line
            pg.fill("#cmd", "")
            pg.keyboard.type("open")
            pg.wait_for_function("() => document.querySelector('#cmdsug .ugs')")
            assert pg.evaluate("() => document.querySelector('#cmdsug .ugs').textContent").startswith("open <PDB id")
            pg.click("#cmdsug .ex >> nth=0")
            assert pg.input_value("#cmd") == "open 7A4M"
            # the next parameter: after an option the box says what it takes; a suggested option is filled in
            pg.fill("#cmd", "")
            pg.keyboard.type("surface probeRadius ")
            pg.wait_for_function("() => document.querySelector('#cmdsug .ugw')")
            assert "probeRadius" in pg.evaluate("() => document.querySelector('#cmdsug .ugw').textContent")
            pg.keyboard.type("2 ")
            pg.wait_for_function("() => [...document.querySelectorAll('#cmdsug .sg code')].some(e => e.textContent.includes('perChain'))")
            pg.keyboard.press("ArrowDown")
            pg.keyboard.press("Enter")
            assert pg.input_value("#cmd").startswith("surface probeRadius 2 perChain")
            # a point light at distance 0 (at its target) still shines: its intensity holds 4 Å from it (d > 0), not d = 0
            r = pg.evaluate("async () => { try { return await window.celerisStudio.command('light add point distance 0'); } catch (e) { return 'ERROR ' + e.message; } }")
            assert not str(r).startswith("ERROR"), r
            L = pg.evaluate("() => window.celerisStudio.scene.lightsOf()")
            pts = [x for x in L if x["P"][3] == 1]
            assert pts and pts[-1]["E"][2] > 0 and all(v == v for v in pts[-1]["D"][:3]), L      # (no NaN axis)
            # path tracing on: the badge spins and counts seconds (preparing / tracing, with the time left once samples come)
            pg.click("#vtrace")                     # (the view's Trace button: the command in the log, the Look's switch on)
            pg.wait_for_function("() => window.celerisStudio.scene.viewer.graphics.raytrace === 'progressive'")
            assert pg.evaluate("() => [...document.querySelectorAll('#cmdlog .in')].some(e => e.textContent.includes('raytrace on'))")
            assert pg.is_checked("#rtsw") and pg.get_attribute("#vtrace", "aria-pressed") == "true"
            # (polled up to 90 s, until a state with the final wording is seen: the tracer compiles slowly in software)
            seen = pg.evaluate("""async () => { const out = new Set(); const b = document.getElementById('rtbadge');
              const ok = s => /^(preparing the path tracer… N s|path tracing N \\/ N · N s)/.test(s);
              for (let k = 0; k < 900; k++) { if (!b.hidden && b.querySelector('.rtspin')) out.add(b.textContent.replace(/[0-9]+/g, 'N'));
                if ([...out].some(ok)) break; await new Promise(r => setTimeout(r, 100)); }
              return [...out]; }""")
            assert any(re.match(r"(preparing the path tracer… N s|path tracing N / N · N s)", x) for x in seen), seen
            pg.uncheck("#rtsw")
            pg.wait_for_function("() => window.celerisStudio.scene.viewer.graphics.raytrace !== 'progressive'")
            assert pg.get_attribute("#vtrace", "aria-pressed") == "false"
            # Reset all (graphics reset all): a light, the haze and path tracing gone, the default preset, the log shows it
            pg.evaluate("async () => { const S = window.celerisStudio; await S.command('light add point'); await S.command('raytrace on'); await S.command('graphics haze on'); }")
            pg.evaluate("async () => { const S = window.celerisStudio; await S.change(sp => { sp.focus_fog = {select: 'A', radius: 4, softness: 3, strength: 0.8}; }, 'fog'); S.scene.model.focus(0, {animate: false}); }")
            pg.click("#rresetall")
            pg.wait_for_function("() => [...document.querySelectorAll('#cmdlog .in')].some(e => e.textContent.includes('graphics reset all'))")
            pg.wait_for_function(idle, timeout=60000)
            sp = pg.evaluate("() => window.celerisStudio.spec()")
            assert not sp.get("lights") and not sp.get("raytrace") and sp.get("render_mode") == "crisp" and "rtHaze" not in (sp.get("graphics") or {}), sp
            assert not sp.get("focus_fog") and pg.evaluate("() => window.celerisStudio.scene.focused") < 0, sp      # (the soft focus and a residue's focus too)
            assert pg.evaluate("() => window.celerisStudio.scene.viewer.graphics.raytrace") != "progressive"
            # a residue in focus (its neighbours in sticks, the rest faded): the chip says so; Esc, Fit and focus off leave it
            chosen = "() => window.celerisStudio.scene.focused"
            pg.evaluate("() => window.celerisStudio.scene.model.focus(0, {animate: false})")
            pg.wait_for_function("() => !document.getElementById('focuschip').hidden")
            pg.locator("body").press("Escape")
            got = pg.evaluate(chosen)
            if got >= 0:                                    # (a first Esc may clear a selection; the second leaves the focus)
                pg.locator("body").press("Escape")
            pg.wait_for_function(chosen + " < 0")
            pg.wait_for_function("() => document.getElementById('focuschip').hidden")
            assert pg.evaluate("() => [...document.querySelectorAll('#cmdlog .in')].some(e => e.textContent.includes('focus off'))")
            pg.evaluate("() => window.celerisStudio.scene.model.focus(0, {animate: false})")
            pg.click("#fit")
            pg.wait_for_function(chosen + " < 0")
            # rainbow N -> C: each chain's first residue blue, its last red; over the model: the first chain's first blue, the
            # last chain's last red, the first chain's last not red
            col = "(r) => window.celerisStudio.scene.residueColour(r)"
            def cols():
                return pg.evaluate("() => { const S = window.celerisStudio.scene, R = S.trace.residues, out = [];"
                                   " for (let r = 0; r < R.key.length; r++) out.push([R.chain0[r], S.residueColour(r)]); return out; }")
            pg.evaluate("() => window.celerisStudio.command('color rainbow')")
            pg.wait_for_function(idle, timeout=60000)
            c = cols()
            hexrgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
            by = {}
            for ch, h in c:
                by.setdefault(ch, []).append(hexrgb(h))
            for ch, L in by.items():
                assert L[0][2] > L[0][0] and L[-1][0] > L[-1][2], (ch, L)       # (blue first, red last)
            pg.evaluate("() => window.celerisStudio.command('color rainbow model')")
            pg.wait_for_function(idle, timeout=60000)
            L = [hexrgb(h) for _, h in cols()]
            assert L[0][2] > L[0][0] and L[-1][0] > L[-1][2]
            first = [hexrgb(h) for ch, h in cols() if ch == c[0][0]]
            assert not (first[-1][0] > first[-1][2] + 60), first                  # (the first chain no longer ends red)
            pg.evaluate("() => window.celerisStudio.command('color bychain')")
            # a lighting preset button runs its command (the log shows it) and sets the rig
            pg.evaluate("() => { const b = document.querySelector('[data-lp=\"rim\"]'); b.closest('details') && (b.closest('details').open = true); b.click(); }")
            pg.wait_for_function("() => [...document.querySelectorAll('#cmdlog .in')].some(e => e.textContent.includes('lighting rim'))")
            rig = pg.evaluate("() => window.CelerisVolume.LIGHT_PRESETS ? window.CelerisVolume.LIGHT_PRESETS.rim.graphics : null")
            g = pg.evaluate("() => window.celerisStudio.spec().graphics")
            if rig:
                assert all(g.get(k) == v for k, v in rig.items()), (rig, g)
            import time as _t
            # Focus at a click (Effects) sets the Camera group's focus offset (focusA, A) - not added to an offset set
            # before (the renderers add focus + focusA) - and clears an older look's box-unit focus
            _find = """() => { const S = window.celerisStudio.scene, c = document.querySelector('#vp canvas').getBoundingClientRect();
              for (let y = c.top + 10; y < c.bottom; y += 4) for (let x = c.left + 10; x < c.right; x += 4) { const a = S.model.atomAt(x, y); if (a && a.atom != null) return [x, y]; } return null; }"""
            pt = pg.evaluate(_find)
            assert pt, "no atom under any pixel of the view"
            if pt:
                got = []
                for before in (0, 40):
                    pg.evaluate(f"() => window.celerisStudio.command('graphics focusA {before} focus 0.2')")
                    pg.wait_for_function(idle, timeout=60000); _t.sleep(0.5)
                    pg.evaluate("() => { const L = document.getElementById('cmdlog'); L.innerHTML = ''; }")
                    pg.evaluate("() => { const b = document.getElementById('pickfocus'); if (b) { const d = b.closest('details'); if (d) d.open = true; b.click(); } }")
                    pt = pg.evaluate(_find)                 # (an atom under the pointer now: the view may have changed since)
                    assert pt, "no atom under any pixel of the view"
                    at = pg.evaluate(f"() => {{ const S = window.celerisStudio.scene, r = S.surfaceAt({pt[0]}, {pt[1]}); return [!!r, document.getElementById('vp').classList.contains('arming'), document.elementFromPoint({pt[0]}, {pt[1]}).tagName]; }}")
                    pg.mouse.click(*pt)
                    try:
                        pg.wait_for_function("() => [...document.querySelectorAll('#cmdlog .in')].some(e => /graphics focusA -?[0-9.]+/.test(e.textContent))", timeout=20000)
                    except Exception:            # (what the click met: the point, the arming, the status and the log)
                        raise AssertionError((before, pt, at, pg.evaluate("() => [document.getElementById('status').textContent, document.getElementById('vp').classList.contains('arming'), [...document.querySelectorAll('#cmdlog > *')].map(e => e.textContent).slice(-5), window.celerisStudio.spec().graphics]")))
                    g = pg.evaluate("() => window.celerisStudio.spec().graphics")
                    assert not g.get("focus"), g
                    got.append(g.get("focusA"))
                    pg.evaluate("() => { const L = document.getElementById('cmdlog'); L.innerHTML = ''; }")
                assert got[0] == got[1], got
                # a click on empty view: nothing there - the focus unchanged (before, the model's hidden map gave a point)
                g0 = pg.evaluate("() => window.celerisStudio.spec().graphics.focusA")
                pg.evaluate("() => { const b = document.getElementById('pickfocus'); if (b) b.click(); }")
                box = pg.evaluate("() => { const r = document.querySelector('#vp canvas').getBoundingClientRect(); return [r.left, r.top]; }")
                pg.mouse.click(box[0] + 6, box[1] + 60)
                pg.wait_for_function("() => /Nothing there/.test(document.getElementById('status').textContent)")
                assert pg.evaluate("() => window.celerisStudio.spec().graphics.focusA") == g0
                pg.keyboard.press("Escape")
            # waiting shows: a slow scene request (held 1.5 s here) puts up the work chip with what runs and its seconds,
            # gone once it is done (a sign of waiting while an assembly is prepared)
            import time as _t
            def _slow(route):
                _t.sleep(1.5); route.continue_()
            pg.route("**/api/project/studio/**", _slow)
            pg.evaluate("() => { window.__cmdp = window.celerisStudio.command('surface #1'); }")
            pg.wait_for_function("() => !document.getElementById('workchip').hidden", timeout=10000)
            txt = pg.inner_text("#workchip")
            assert re.search(r"\d+ s", txt), txt
            pg.evaluate("() => window.__cmdp")
            pg.unroute("**/api/project/studio/**")
            pg.wait_for_function("() => document.getElementById('workchip').hidden", timeout=10000)
            pg.evaluate("() => window.celerisStudio.command('style #1 cartoon')")
            pg.wait_for_function(idle, timeout=60000)
            pg.wait_for_function("() => document.getElementById('workchip').hidden", timeout=10000)
            # the side panels' widths: drag the left one's edge 120 px wider, kept on reload, double-click: as it was
            w0 = pg.evaluate("() => document.querySelector('aside.side:not(.right)').getBoundingClientRect().width")
            # the handles cover none of the view (a box select from the view's edge is a box select)
            lap = pg.evaluate("""() => { const c = document.querySelector('#vp canvas').getBoundingClientRect();
              const l = document.querySelector('.sizer[data-side="left"]').getBoundingClientRect(), r = document.querySelector('.sizer[data-side="right"]').getBoundingClientRect();
              return [l.right - c.left, c.right - r.left]; }""")
            assert lap[0] <= 0.5 and lap[1] <= 0.5, lap
            box = pg.locator('.sizer[data-side="left"]').bounding_box()
            x, y = box["x"] + box["width"] / 2, box["y"] + 200
            pg.mouse.move(x, y); pg.mouse.down(); pg.mouse.move(x + 60, y); pg.mouse.move(x + 120, y); pg.mouse.up()
            w1 = pg.evaluate("() => document.querySelector('aside.side:not(.right)').getBoundingClientRect().width")
            assert abs(w1 - w0 - 120) < 6, (w0, w1)
            # (the page's load event on a 2-core runner with software WebGL comes after Playwright's 30 s default)
            pg.reload(wait_until="domcontentloaded", timeout=120000); pg.wait_for_function(idle, timeout=120000)
            w2 = pg.evaluate("() => document.querySelector('aside.side:not(.right)').getBoundingClientRect().width")
            assert abs(w2 - w1) < 2, (w1, w2)
            pg.dblclick('.sizer[data-side="left"]')
            w3 = pg.evaluate("() => document.querySelector('aside.side:not(.right)').getBoundingClientRect().width")
            assert abs(w3 - w0) < 2, (w0, w3)
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


def test_object_keys_are_plain_words():
    """Words and commands such as __proto__ or constructor never reach Object.prototype (the count
    tables are plain objects in the browser's storage)."""
    got = node(INFO + """
      const m = JSON.parse('{"v":1,"uni":{},"trans":{},"ctx":{},"phrase":{"__proto__":{"x":1}},"lines":{},"n":0}');
      G.learn(m, 'set bgColor white', info(), '__proto__ constructor prototype white');
      G.learn(m, '__proto__', info(), 'constructor');
      const top = G.suggest('__proto__ constructor white', m, info(), 3).map(s => s.line);
      return {polluted: [({}).x, ({})['set bgcolor white'], Object.keys(Object.prototype).length],
        phrase: Object.keys(m.phrase).sort(), stored: JSON.stringify(Object.getOwnPropertyDescriptor(m.phrase, '__proto__').value),
        uni: Object.keys(m.uni), top};""")
    assert got["polluted"] == [None, None, 0]
    # (the stored own __proto__ key is left as it was: not counted into, not read as the prototype)
    assert got["phrase"] == ["__proto__", "white"] and got["stored"] == '{"x":1}' and got["uni"] == ["set bgcolor white"]
    assert got["top"][0] == "set bgColor white"


def test_careful_commands_fill_only_and_prune_bounds_words():
    """A suggestion that saves, opens or removes only fills the line (save scene.json must not run on one keypress);
    prune keeps at most 2000 words and recounts n; a stored model of the wrong shape is not used."""
    got = node(INFO + """
      const m = G.empty();
      G.learn(m, 'close #1', info(), null); G.learn(m, 'light delete all', info(), null);
      const sv = G.suggest('save', m, info(), 10).concat(G.suggest('close', m, info(), 5), G.suggest('light', m, info(), 5));
      const p = G.empty();
      for (let k = 0; k < 2500; k++) G.learn(p, 'turn y 90', info(), 'w' + k);
      G.prune(p);
      return {fills: sv.map(s => [s.line, s.fill]), words: Object.keys(p.phrase).length, n: p.n, uni: p.uni['turn y 90'],
        usable: [G.usable(G.empty()), G.usable({v: 1, uni: {}, n: 0}), G.usable(null), G.usable({v: 1, uni: [], trans: {}, ctx: {}, phrase: {}, lines: {}, n: 0})],
        tilde: G.VERBS.has('~show')};""")
    fills = dict(got["fills"])
    assert fills and all(fills[k] for k in fills if k.startswith(("save", "close", "light delete"))), fills
    assert "save scene.json" in fills and "close #1" in fills
    assert got["words"] == 2000 and got["n"] == got["uni"] == 2500
    assert got["usable"] == [True, False, False, False] and got["tilde"]


def test_usage_and_every_example_runs():
    """A line whose first word is a command shows its usage (syntax, what it does, examples, the specification forms
    for commands that take one); every example is a command the command line runs."""
    got = node(INFO + """
      const out = [];
      for (const [cmd, ex] of Object.entries(G.EXAMPLES)) {
        if (!C.COMMANDS[cmd]) { out.push([cmd, 'err', 'no such command']); continue; }
        for (const e of ex) {
          if (e.startsWith('open ')) continue;                   // (a fetch: the stand-in opens nothing)
          const line = e.replace(/\\{map\\}/g, '#3'), sp = scene(), calls = [];
          const c = ctxOf(sp, calls); c.selectOp = (op, a) => 'selection ' + op;
          c.nameSelection = async (n, t) => 'selection ' + n;         // (the page's: studio.js ctx)
          c.newLight = (kind, at) => ({kind, position: [0, 0, 10], target: [0, 0, 0], intensity: 1, on: true});
          try { out.push([line, 'ok', await C.run(line, c)]); } catch (er) { out.push([line, 'err', er.message]); }
        }
      }
      const u = q => G.usage(q, C.COMMANDS, info());
      return {out, open: u('open'), colour: u('colour /A'), neg: u('~show ligand'), part: u('vol'), none: u('white background'),
        sel: u('select '), vol: u('volume ').examples, missing: Object.keys(C.COMMANDS).filter(k => !G.EXAMPLES[k])};""")
    bad = [x for x in got["out"] if x[1] != "ok"]
    assert not bad, bad
    assert not got["missing"], got["missing"]                 # (every command has examples)
    assert got["open"]["syntax"].startswith("open <PDB id") and "open 7A4M" in got["open"]["examples"]
    assert got["open"]["spec"] is None and got["sel"]["spec"].startswith("#1 a model")
    assert got["colour"]["cmd"] == "color" and got["neg"]["cmd"] == "hide"
    assert got["part"] is None and got["none"] is None
    assert got["vol"][0] == "volume #3 sdLevel 3"


def test_next_parameter_suggestions():
    """The command line's next parameter: after a command's options its remaining ones, after an
    option its values (choices) or what it takes; options given are marked in the usage; a well-formed command line
    never falls back to word matching (surface ... probeRadius 8 does not list coulombic)."""
    got = node(INFO + """
      const I = info({commands: C.COMMANDS});
      const top = q => G.suggest(q, G.empty(), I, 6).map(s => s.line);
      const u = G.usage('surface #1/A probeRadius ', C.COMMANDS, I);
      return {after: top('surface #1/A probeRadius 8 '), val: top('surface #1/A perChain '), pre: top('surface #1/A g'),
        xs: top('cartoon style xsection '), light: top('lighting soft '), typing: top('surface #1/A probeRadius 8'),
        phrase: top('show the ligand as sticks'), used: u.used, expect: u.expect,
        opts: Object.keys(G.optionsOf(C.COMMANDS.surface[0]).opts), showWords: G.optionsOf(C.COMMANDS.show[0]).words};""")
    assert got["after"] == ["surface #1/A probeRadius 8 perChain ", "surface #1/A probeRadius 8 gaussian ",
                            "surface #1/A probeRadius 8 gridSpacing "]
    assert got["val"] == ["surface #1/A perChain true ", "surface #1/A perChain false "]
    assert got["pre"] == ["surface #1/A gaussian ", "surface #1/A gridSpacing "]
    assert got["xs"][:4] == ["cartoon style xsection rect ", "cartoon style xsection stadium ", "cartoon style xsection oval ",
                             "cartoon style xsection barbell "]                       # (studio-cartoon: rect first, barbell)
    assert got["light"][0] == "lighting soft shadows " and not any("palette" in x for x in got["light"])
    assert not any("coulombic" in x for x in got["typing"])
    assert {"show ligand atoms", "style ligand stick"} & set(got["phrase"][:2])
    assert got["used"] == ["probeRadius"] and got["expect"]["name"] == "probeRadius" and "radius" in got["expect"]["hint"]
    assert got["opts"] == ["probeRadius", "perChain", "gaussian", "gridSpacing"]
    assert "cartoons" in got["showWords"] and "atoms" in got["showWords"]


def test_every_command_is_a_verb():
    """Every command the command line runs is a verb for the suggestions: the page's Enter / Tab
    replace a line whose first word is not in VERBS with suggestion 0, so a typed 'molecules type t1 color red' or
    'slab position 0.5' became another command; such a line also gets its next parameters offered."""
    got = node(INFO + """
      const I = info({commands: C.COMMANDS});
      return {missing: Object.keys(C.COMMANDS).filter(k => !G.VERBS.has(k)),
        mol: G.suggest('molecules ', G.empty(), I, 6).map(s => s.line),
        slab: G.suggest('slab ', G.empty(), I, 6).map(s => s.line)};""")
    assert got["missing"] == []
    assert got["mol"] and all(x.startswith("molecules ") for x in got["mol"]), got["mol"]
    assert got["slab"] and all(x.startswith("slab ") for x in got["slab"]), got["slab"]
