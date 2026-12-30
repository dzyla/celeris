# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Command scripts in the Studio (web/studioscript.js, celeris/studio_script.py; docs/studio.md "Command scripts"):
comments and line numbers, the runner (an error names the file and the line, nested scripts, a loop and the depth
refused, script stop), the session log as a script, the server's paths (only below the project's studio/ folder: '..',
absolute paths, links, other extensions and large files refused), the user's startup script (CELERIS_CONFIG_DIR) and
the Studio page (SwiftShader): run from a project file and from the Scenes tab, an error's line, save script, the
startup script run when a scene gets its first model, a dropped .cxc file."""
import json
import os
import shutil
import subprocess

import pytest

from celeris import studio_script as ss

NODE = shutil.which("node")
WEB = os.path.join(os.path.dirname(ss.__file__), "web")
DATA = os.path.join(os.path.dirname(__file__), "data")


def _node(body):
    src = ("const C = require(process.argv[1]), S = require(process.argv[2]);\n"
           f"(async () => {{ const out = await (async () => {{ {body} }})(); process.stdout.write(JSON.stringify(out)); }})();")
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "studiocmd.js"), os.path.join(WEB, "studioscript.js")],
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_parse_and_comments():
    got = _node("""
      const sc = S.parse('# a demo\\ncolor #1 red   # the receptor\\n\\n  label /A:5 text "a # b"\\ncolor /A #ff0000\\r\\nturn y 90 #\\n#only\\n', 'demo.cxc');
      let big = null; try { S.parse('x\\n'.repeat(S.MAX_LINES + 2)); } catch (e) { big = e.message; }
      return {sc, big, keep: ['save script a', 'save a.cxc', 'script list', 'startup save', 'run startup', 'run demo', 'color red'].map(S.keepInLog),
        coll: ['run demo', 'run startup', 'open demo.cxc', 'open "my demo.cxc"', 'open 1BRS', 'startup run'].map(S.collapses),
        runs: ['run demo', 'run startup', 'startup run', 'startup on', 'color red'].map(S.runsScript),
        text: S.sessionText(['color red', 'save script x', 'turn y 90'], '2026-11-23 10:00')};""")
    assert got["sc"]["name"] == "demo.cxc"
    assert got["sc"]["lines"] == [{"n": 2, "line": "color #1 red"}, {"n": 4, "line": 'label /A:5 text "a # b"'},
                                  {"n": 5, "line": "color /A #ff0000"}, {"n": 6, "line": "turn y 90"}]
    assert "at most 5000 lines" in got["big"]
    assert got["keep"] == [False, False, False, False, False, True, True]
    assert got["coll"] == [True, False, True, True, False, False]
    assert got["runs"] == [True, True, True, False, False]
    assert got["text"].splitlines() == ["# Celeris Studio command script, saved 2026-11-23 10:00 from the session's log (2 commands)",
                                        "color red", "turn y 90"]


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_runner_lines_nesting_and_stop():
    """Each line through the command line in turn; an error stops the script with its file and line (nested: both);
    a script that runs itself (directly or through another) is refused, more than four deep too; script stop ends the
    running script before its next line; save script writes the log without the script commands."""
    got = _node("""
      const files = {'studio/scripts/a.cxc': '# A\\ncolor #1 red\\n\\nrun b\\n', b: 'lighting soft\\ncolr /A red\\n', loop: 'color red\\nrun loop2\\n', loop2: 'run loop\\n',
        d1: 'run d2', d2: 'run d3', d3: 'run d4', d4: 'run d5', d5: 'color red', slow: 'pause\\ncolor red\\ncolor blue\\n'};
      const ran = [], saved = [];
      let release = null;
      const ctx = {objects: () => [], spec: () => ({objects: []}),
        scriptRead: async w => { const t = files[w]; if (t == null) throw new Error('no script ' + w); return {name: w.split('/').pop(), path: w, text: t}; },
        scriptExec: async l => { ran.push(l); if (l === 'pause') { await new Promise(r => { release = r; }); return ''; } if (/^(color|lighting)/.test(l)) return 'ok'; return C.run(l, ctx); },
        sessionLog: () => ['color /A red', 'run demo', 'save script x', 'startup on', 'turn y 90'],
        scriptSave: async (n, t) => { saved.push([n, t]); return {path: 'studio/scripts/' + n + '.cxc', lines: 3}; }};
      const res = async l => { try { return ['ok', await C.run(l, ctx)]; } catch (e) { return ['err', e.message]; } };
      const out = {nested: await res('run studio/scripts/a.cxc'), ran: ran.splice(0), loop: await res('run loop'), deep: await res('run d1')};
      ran.splice(0);
      const p = res('run slow');
      await new Promise(r => setTimeout(r, 20));
      out.running = S.running(); out.stop = await res('script stop'); release();
      out.slow = await p; out.slowRan = ran.splice(0); out.after = S.running();
      out.save = await res('save script demo'); out.saved = saved; out.open = await res('open b');
      return out;""")
    assert got["nested"] == ["err", "a.cxc line 4: b line 2: unknown command 'colr'. Type help for the list."], got["nested"]
    assert got["ran"] == ["color #1 red", "run b", "lighting soft", "colr /A red"]
    assert got["loop"][0] == "err" and "loop line 2: loop2 line 1: loop: already running" in got["loop"][1]
    assert got["deep"][0] == "err" and "at most 4 deep" in got["deep"][1]
    assert got["running"] == ["slow"] and got["stop"] == ["ok", "stopping slow (before its next line)"]
    assert got["slow"] == ["err", "slow line 2: stopped (script stop)"] and got["slowRan"] == ["pause"] and got["after"] == []
    assert got["save"][0] == "ok" and "studio/scripts/demo.cxc" in got["save"][1]
    name, text = got["saved"][0]
    assert name == "demo" and text.splitlines()[1:] == ["color /A red", "run demo", "turn y 90"]
    assert got["open"] == ["err", "ctx.open is not a function"]          # (open b: no script's extension - studiocmd's own open)


def test_paths_refused_and_kept_in_the_studio_folder(tmp_path):
    root = tmp_path / "p"
    (root / "studio" / "scripts").mkdir(parents=True)
    (root / "studio" / "scripts" / "a.cxc").write_text("color red\n", encoding="utf-8")
    (root / "studio" / "top.txt").write_text("turn y 90\n", encoding="utf-8")
    (root / "models").mkdir()
    (root / "models" / "x.cxc").write_text("color red\n", encoding="utf-8")
    outside = tmp_path / "secret.cxc"
    outside.write_text("color blue\n", encoding="utf-8")
    os.symlink(outside, root / "studio" / "scripts" / "link.cxc")
    os.symlink(tmp_path, root / "studio" / "dirlink")
    R = str(root)
    assert ss.read(R, "a")["text"] == "color red\n" and ss.read(R, "studio/scripts/a.cxc")["path"] == "studio/scripts/a.cxc"
    assert ss.read(R, "studio/top.txt")["name"] == "top.txt"
    for bad, why in (("../secret.cxc", "outside|studio/ folder|'..'"), ("studio/../models/x.cxc", "'..'"),
                     ("/etc/passwd.cxc", "a path in the project"), ("models/x.cxc", "studio/ folder"),
                     ("studio/scripts/a.py", ".cxc or .txt"), ("studio/scripts/link.cxc", "link"),
                     ("studio/dirlink/secret.cxc", "link"), ("C:/x.cxc", "a path in the project"), ("..", "script name")):
        with pytest.raises(ValueError, match=why):
            ss.read(R, bad)
    with pytest.raises(FileNotFoundError):
        ss.read(R, "none")
    big = root / "studio" / "scripts" / "big.cxc"
    big.write_text("color red\n" * 30000, encoding="utf-8")
    with pytest.raises(ValueError, match="256 kB"):
        ss.read(R, "big")
    big.unlink()
    with pytest.raises(ValueError, match="NUL"):
        ss.save(R, "n", "color red\x00")
    d = ss.save(R, "demo 1", "color red\r\nturn y 90")
    assert d == {"path": "studio/scripts/demo 1.cxc", "name": "demo 1.cxc", "lines": 2}
    assert (root / "studio" / "scripts" / "demo 1.cxc").read_text(encoding="utf-8") == "color red\nturn y 90\n"
    with pytest.raises(ValueError):
        ss.save(R, "../x", "color red")
    assert sorted(x["path"] for x in ss.listing(R)) == ["studio/scripts/a.cxc", "studio/scripts/demo 1.cxc", "studio/top.txt"]
    assert ss.delete(R, "demo 1") and not ss.delete(R, "demo 1")


def test_startup_file_in_the_config_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "conf"))
    st = ss.startup()
    assert st["text"] == "" and not st["on"] and st["path"] == str(tmp_path / "conf" / "studio_startup.cxc")
    st = ss.save_startup("# look\nlighting soft\n")
    assert st["on"] and st["text"] == "# look\nlighting soft\n"
    st = ss.save_startup(on=False)
    assert not st["on"] and (tmp_path / "conf" / "studio_startup.off").exists()
    st = ss.save_startup(on=True)
    assert st["on"] and not (tmp_path / "conf" / "studio_startup.off").exists()
    assert not ss.save_startup("# comments only\n")["on"]


def test_routes(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from celeris import access, webapp
    from celeris.project import Project
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "conf"))
    for p in ("script/save", "script/delete"):
        assert access.ROUTES[("POST", "/api/project/studio/" + p)].perm == "edit"
    assert access.ROUTES[("POST", "/api/project/studio/startup/save")].perm == "dashboard"    # (the account's file)
    prj = Project(str(tmp_path / "p"))
    H = {"x-celeris-project": prj.root}
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root)
    try:
        c = TestClient(app)
        assert "/web/studioscript.js" in c.get("/studio").text
        s = c.post("/api/project/studio/script/save", json={"name": "demo", "text": "color red\n"}, headers=H).json()
        assert s["path"] == "studio/scripts/demo.cxc"
        assert c.get("/api/project/studio/script", params={"path": "demo"}, headers=H).json()["text"] == "color red\n"
        assert c.get("/api/project/studio/script", params={"path": "../x.cxc"}, headers=H).status_code == 400
        assert c.get("/api/project/studio/script", params={"path": "nope"}, headers=H).status_code == 404
        assert [x["path"] for x in c.get("/api/project/studio/sources", headers=H).json()["scripts"]] == ["studio/scripts/demo.cxc"]
        assert c.get("/api/project/studio/scripts", headers=H).json()["scripts"][0]["name"] == "demo.cxc"
        st = c.post("/api/project/studio/startup/save", json={"text": "lighting soft\n"}, headers=H).json()
        assert st["on"] and c.get("/api/project/studio/startup", headers=H).json()["text"] == "lighting soft\n"
        assert c.post("/api/project/studio/startup/save", json={"on": "no"}, headers=H).status_code == 400
        assert c.post("/api/project/studio/script/delete", json={"path": "studio/scripts/demo.cxc"}, headers=H).json()["ok"]
        assert c.post("/api/project/studio/script/delete", json={"path": "studio/scripts/demo.cxc"}, headers=H).status_code == 404
    finally:
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)
    ro = webapp.create(str(tmp_path / "web2"), project_dir=prj.root, view_only=True)
    try:
        c = TestClient(ro)
        assert c.post("/api/project/studio/script/save", json={"name": "x", "text": "color red"}, headers=H).status_code == 403
        assert c.post("/api/project/studio/startup/save", json={"on": False}, headers=H).status_code == 403
    finally:
        ro.state.stop_loops(5.0)
        if ro.state.stop_loops in webapp._running:
            webapp._running.remove(ro.state.stop_loops)


def _chromium_ok():
    from test_studio import _chromium
    return _chromium()


LOG = "() => [...document.querySelectorAll('#cmdlog > div')].map(d => d.className + '|' + d.textContent)"


@pytest.mark.skipif(NODE is None or not _chromium_ok(), reason="needs playwright and its Chromium")
def test_scripts_in_a_browser(tmp_path, monkeypatch):
    """The Studio page with SwiftShader: the startup script runs once the first model is drawn (?load=), not again for
    a second model; run studio/scripts/look.cxc (each line logged as a script's) gives the spec the same lines typed
    give; the Scenes tab lists it and its Run button runs it; an error names the line; save script writes the session
    log (run lines in place of their scripts' lines) and running it on a fresh page gives the same spec; a .cxc file
    dropped on the page runs."""
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from celeris.project import Project
    conf = tmp_path / "conf"
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(conf))
    ss.save_startup("# a default look\ncolor bfactor\n")
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"))
    shutil.copy(os.path.join(DATA, "frag_bpti.pdb"), os.path.join(prj.root, "models", "bpti.pdb"))
    shutil.copy(os.path.join(DATA, "frag_protein.pdb"), os.path.join(prj.root, "models", "prot.pdb"))
    sd = os.path.join(prj.root, "studio", "scripts")
    os.makedirs(sd)
    look = "# the figure's look\ncolor bychain   # chains\nlighting soft\n\nstyle protein stick\n"
    with open(os.path.join(sd, "look.cxc"), "w", encoding="utf-8") as fh:
        fh.write(look)
    with open(os.path.join(sd, "broken.cxc"), "w", encoding="utf-8") as fh:
        fh.write("color bychain\n# fine so far\ncolr /A red\nlighting full\n")
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    port = sock.getsockname()[1]
    idle = "() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy && window.celerisStudio.scene.model"
    spec = "() => window.celerisStudio.spec()"
    cmd = "async (l) => { try { return await window.celerisStudio.command(l); } catch (e) { return 'ERROR ' + e.message; } }"
    url = f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/bpti.pdb"
    strip = lambda s: {k: v for k, v in s.items() if k not in ("camera",)}      # noqa: E731
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 800})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))

            def settle(page=None, fn=idle):
                page = page or pg
                page.wait_for_timeout(150)
                page.wait_for_function(fn, timeout=120000)
            pg.goto(url)
            settle()
            # the startup script ran once the model was drawn: its line logged as a script's
            settle(fn="() => window.celerisStudio.spec().objects[0].color_by === 'b' && !window.celerisStudio.busy")
            log = pg.evaluate(LOG)
            assert any(x.startswith("in sc|› color bfactor") for x in log), log
            assert any("startup script (" in x for x in log)
            # a second model: no startup again
            n0 = sum("startup script (" in x for x in pg.evaluate(LOG))
            assert not pg.evaluate(cmd, "open models/prot.pdb").startswith("ERROR")
            settle()
            assert sum("startup script (" in x for x in pg.evaluate(LOG)) == n0
            assert not pg.evaluate(cmd, "close #2").startswith("ERROR")
            settle()
            # run a project script: each line logged as a script's, the same spec as the lines typed
            start = pg.evaluate(spec)
            r = pg.evaluate(cmd, "run studio/scripts/look.cxc")
            assert r == "look.cxc: 3 commands run", r
            settle()
            after = pg.evaluate(spec)
            sc_lines = [x.split("|", 1)[1] for x in pg.evaluate(LOG) if x.startswith("in sc|")][-3:]
            assert sc_lines == ["› color bychain", "› lighting soft", "› style protein stick"], sc_lines
            pg2 = b.new_page(viewport={"width": 1200, "height": 800})
            pg2.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}")
            pg2.wait_for_function("() => window.celerisStudio && !window.celerisStudio.busy", timeout=120000)
            pg2.evaluate("async (s) => { await window.celerisStudio.apply(s); }", start)
            settle(pg2)
            for line in ("color bychain", "lighting soft", "style protein stick"):
                assert not pg2.evaluate(cmd, line).startswith("ERROR"), line
            settle(pg2)
            assert strip(pg2.evaluate(spec)) == strip(after)
            # an error: the file and its line; the lines before it kept
            pg.evaluate(cmd, "lighting flat")
            flat = pg.evaluate(spec)["lighting"]
            r = pg.evaluate(cmd, "run broken")
            assert r.startswith("ERROR broken.cxc line 3: "), r
            settle()
            assert pg.evaluate(spec)["lighting"] == flat           # (its line 4, lighting full, never ran)
            # the Scenes tab: the scripts listed, Run runs one (its command logged)
            pg.evaluate("() => { document.querySelectorAll('.pane').forEach(p => { p.hidden = p.dataset.p !== 'scn'; }); }")
            chips = pg.evaluate("() => [...document.querySelectorAll('#scripts [data-run]')].map(b => b.dataset.run)")
            assert chips == ["studio/scripts/broken.cxc", "studio/scripts/look.cxc"], chips
            pg.click("#scripts [data-run='studio/scripts/look.cxc']")
            settle(fn="() => [...document.querySelectorAll('#cmdlog .in')].some(d => d.textContent === '› run studio/scripts/look.cxc') && !window.celerisStudio.busy")
            # save script: the session's log (the run lines in place of their scripts' lines, failed lines left out)
            r = pg.evaluate(cmd, "save script session")
            assert "studio/scripts/session.cxc" in r, r
            saved = open(os.path.join(sd, "session.cxc"), encoding="utf-8").read().splitlines()
            body = [x for x in saved if not x.startswith("#")]
            # (the startup's line after the page's load; a script run to its end as its run line; a failed one's
            # lines that ran - not the failing line nor its run line; save script itself left out)
            assert body == ["color bfactor", "open models/prot.pdb", "close #2", "run studio/scripts/look.cxc", "lighting flat",
                            "color bychain", "run studio/scripts/look.cxc"], body
            final = pg.evaluate(spec)
            # the saved script on a fresh page from the same start (startup off: its line is in the script)
            assert "off" in pg.evaluate(cmd, "startup off")
            pg2.evaluate("async (s) => { await window.celerisStudio.apply(s); }", start)
            settle(pg2)
            r = pg2.evaluate(cmd, "run session")
            assert not r.startswith("ERROR"), r
            settle(pg2)
            got = strip(pg2.evaluate(spec))
            want = strip(final)
            assert got == want
            pg2.close()
            # a .cxc file dropped on the window: read in the page and run
            pg.evaluate("""async () => {
              const f = new File(['# dropped\\nlighting full\\n'], 'drop.cxc', {type: 'text/plain'});
              const dt = new DataTransfer(); dt.items.add(f);
              window.dispatchEvent(new DragEvent('drop', {dataTransfer: dt, bubbles: true, cancelable: true}));
            }""")
            settle(fn="() => window.celerisStudio.spec().lighting === 'full' && !window.celerisStudio.busy")
            assert any(x.startswith("in sc|› lighting full") for x in pg.evaluate(LOG))
            assert not os.path.exists(os.path.join(prj.root, "uploads", "drop.cxc"))
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)
