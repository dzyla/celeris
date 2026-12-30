# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's ligand-site preset (web/studioligsite.js; docs/studio.md "Ligand sites"): `ligand site` as a recipe of the
Studio's own commands (the exact lines for the ATP of tests/data/frag_atp_site.pdb - a residue fragment of PDB 1ATP,
protein kinase A with ATP, two Mn2+ and the PKI peptide), its options (within, surface, contacts, labels, glycans), a
second run and `ligand site off` (what the preset set removed), refusals, the Coulombic colour of a part (the pocket
surface's), and on the page (SwiftShader): the Selection tab's button and the typed command log the same lines, one
undo step, the lines typed again give the same scene, the pocket = the residues with a heavy atom within 5 A of the
ATP (numpy on the same file), the view centred on the site and its clip planes at the site's extent (the Graphics
panel shows them), its hydrogen bonds drawn."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from celeris import modelval as mv

DATA = os.path.join(os.path.dirname(__file__), "data")
NODE = shutil.which("node")
WEB = os.path.join(os.path.dirname(mv.__file__), "web")


def _pocket(d=5.0):
    """(residue keys 'E:49' with a heavy atom within d A of the ATP's, the ligand excluded; the closest margin to d)."""
    m = mv.read_model(os.path.join(DATA, "frag_atp_site.pdb"))
    heavy = ~np.isin(m.element.astype(str), ("H", "D"))
    X, rn, ch, rs = m.xyz[heavy], m.resname[heavy], m.chain[heavy], m.resseq[heavy]
    lig = rn == "ATP"
    D = np.sqrt(((X[:, None, :] - X[None, lig, :]) ** 2).sum(-1)).min(1)
    keys = np.char.add(np.char.add(ch.astype(str), ":"), rs.astype(str))
    near, margin = set(), 99.0
    for k in set(keys[~lig]):
        dm = D[keys == k].min()
        margin = min(margin, abs(dm - d))
        if dm <= d:
            near.add(str(k))
    return near, margin


def _centre(d=5.0):
    """The site's centre (A): the mean of the ligand's and its residues within d A's heavy atoms (studio.js siteOf)."""
    m = mv.read_model(os.path.join(DATA, "frag_atp_site.pdb"))
    near, _ = _pocket(d)
    keys = np.char.add(np.char.add(m.chain.astype(str), ":"), m.resseq.astype(str))
    return m.xyz[np.isin(keys, list(near)) | (m.resname == "ATP")].mean(0)


def _node(body, data=None):
    src = ("const C = require(process.argv[1]), LS = require(process.argv[2]);\n"
           "const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
           f"(async () => {{ const out = await (async () => {{ {body} }})(); process.stdout.write(JSON.stringify(out)); }})();")
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "studiocmd.js"), os.path.join(WEB, "studioligsite.js")],
                       input=json.dumps(data or {}), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# a page's context for the commands in node: the scene's spec, its ligands, the selection as text (select within d
# writes 'within d of ...': the page's own selection is residues)
CTX = """
const ATP = {object: 0, chain: 'E', num: '355', name: 'ATP', atoms: 31, order: 0, spec: '/E:355', text: 'E:355'};
const NAG = {object: 0, chain: 'E', num: '400', name: 'NAG', atoms: 14, order: 1, spec: '/E:400', text: 'E:400'};
const GOL = {object: 0, chain: 'I', num: '501', name: 'GOL', atoms: 6, order: 2, spec: '/I:501', text: 'I:501'};
let LIGS = [ATP, GOL];
const sp = {objects: [{type: 'model', style: 'cartoon', color_by: 'chain', visible: true, source: {path: 'models/site.pdb'}}], reps: []};
let cur = '', said = [], asked = null;
const ctx = {spec: () => JSON.parse(JSON.stringify(sp)), objects: () => sp.objects.map((o, i) => ({type: o.type, name: 'o' + i})),
  change: async (fn, what) => { const n = JSON.parse(JSON.stringify(sp)); const m = fn(n); for (const k of Object.keys(sp)) if (!(k in n)) delete sp[k]; Object.assign(sp, n); return m || what; },
  ligands: o => { asked = o; return LIGS.concat(o && o.glycans ? [NAG] : []); }, siteOf: q => ({center: [1, 2, 3], reach: 7.3}),
  select: q => { cur = q; return 'selected'; }, selection: () => cur,
  selectOp: (op, a) => { cur = op === 'within' ? `within ${a} of ${cur}` : op === 'add' ? `${cur}, ${a}` : `(${cur}) - ${a}`; return op; },
  focus: q => 'centred on ' + q, fit: () => {}, centreView: c => {}, clipExtent: t => (t ? {front: -9.25, back: 8.5} : null), exportSettings: ex => { sp.export = Object.assign({}, sp.export, ex); return 'export'; }, say: l => said.push(l)};
const run = async l => { said = []; try { return [l, 'ok', await C.run(l, ctx), said]; } catch (e) { return [l, 'err', e.message, said]; } };
const spec = () => JSON.parse(JSON.stringify(sp));
"""

LINES = ['select /E:355',
         'layer add /E:355 style ball name "ligand site: ligand"',
         'hbonds /E:355 to rest distance name site_hb',
         'contacts /E:355 to rest waters false labels name site_ct',
         'select within 5',
         'layer add ~sel style cartoon name "ligand site: rest"',
         'fade sel amount 0.62 to background',
         'view center 1,2,3',
         'clip around sel pad 2',
         'view sel',
         'export fit false',
         'select subtract /E:355',
         'layer add sel style sticks name "ligand site: pocket"',
         'select clear']


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_recipe_lines_and_spec():
    """The ATP's site: the lines (the largest ligand chosen, the other named), the spec they leave (named layers in
    order, the two analyses, the fade of all but the site, the slab), a second run replacing the first, off."""
    got = _node(CTX + """
      const a = await run('ligand site');
      const s1 = spec();
      const b = await run('ligand site /E:355 within 4 surface hydrophobicity');
      const s2 = spec();
      const c = await run('ligand site off');
      const s3 = spec();
      const d = await run('ligand site off');
      return {a, s1, b, s2, c, s3, d};""")
    ok, msg, lines = got["a"][1], got["a"][2], got["a"][3]
    assert ok == "ok", msg
    assert lines == LINES, lines
    assert msg.startswith("ligand site of ATP /E:355 within 5 Å (the largest of 2 ligands; another: ligand site /I:501)"), msg
    s = got["s1"]
    assert [(e["name"], e["style"], e["select"]) for e in s["reps"]] == [
        ("ligand site: ligand", "ball", "E:355"), ("ligand site: rest", "cartoon", "~within 5 of E:355"),
        ("ligand site: pocket", "sticks", "(within 5 of E:355) - E:355")]
    assert s["analysis"] == [{"id": "site_hb", "kind": "hbonds", "a": "E:355", "b": "rest", "lengths": True},
                             {"id": "site_ct", "kind": "contacts", "a": "E:355", "b": "rest", "waters": False, "labels": True}]
    assert s["coloring"]["fade"] == {"select": "within 5 of E:355", "amount": 0.62, "to": "background"}
    assert s["clip"] == {"mode": "planes", "front_a": -11.25, "back_a": 10.5} and s["export"]["fit"] is False
    # again, within 4 and the pocket's surface: the first site removed first, the surface layer and its colour after
    lb = got["b"][3]
    assert got["b"][1] == "ok", got["b"][2]
    assert lb[:4] == ["layer 3 delete", "layer 2 delete", "layer 1 delete", "analysis delete site_hb site_ct"] and lb[4] == "fade off"
    assert "select within 4" in lb and lb[-3:] == ['layer add sel style surface transparency 0.55 name "ligand site: surface"',
                                                   "color sel byhydrophobicity", "select clear"]
    s = got["s2"]
    assert [e.get("name") for e in s["reps"]] == ["ligand site: ligand", "ligand site: rest", "ligand site: pocket", "ligand site: surface", None]
    assert s["reps"][3]["transparency"] == 0.55 and s["reps"][4] == {"select": "(within 4 of E:355) - E:355", "style": "keep", "color_by": "hydrophobicity"}
    assert len(s["analysis"]) == 2
    # off: every layer, both analyses, the fade and the clip gone (the colour layer of the pocket's surface too)
    assert got["c"][1] == "ok" and got["c"][3] == ["layer 5 delete", "layer 4 delete", "layer 3 delete", "layer 2 delete", "layer 1 delete",
                                                  "analysis delete site_hb site_ct", "fade off", "clip off"], got["c"]
    s = got["s3"]
    assert s["reps"] == [] and s["analysis"] == [] and "clip" not in s and not (s.get("coloring") or {}).get("fade")
    assert got["d"][2] == "no ligand site drawn"


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_site_off_puts_the_view_back():
    """With the named views (studiomovie.js on the page): the recipe's first line keeps the view before the site
    ('.fit': the export framed the scene - the site's export fit false is put back); a site drawn again keeps the first
    one's; off goes back to it and deletes it after the site's own removals."""
    got = _node(CTX + """
      globalThis.CelerisStudioMovie = {};
      const back = [];
      C.extend('view named', {of: 'view', hidden: true,
        claims: a => ['name', 'delete'].includes(String(a[0])) || Object.hasOwn(sp.views || {}, a[0]),
        run: async (a, cx) => {
          if (a[0] === 'name') return cx.change(s => { s.views = Object.assign({}, s.views, {[a[1]]: {distance: 1}}); return 'view saved'; });
          if (a[0] === 'delete') return cx.change(s => { const v = Object.assign({}, s.views); delete v[a[1]]; s.views = v; return 'view deleted'; });
          back.push(a[0]); return 'view ' + a[0]; }});
      const a = await run('ligand site');
      const v1 = Object.keys(sp.views || {});
      const b = await run('ligand site /E:355 within 4');
      const v2 = Object.keys(sp.views || {});
      const c = await run('ligand site off'), v3 = sp.views, fit = (sp.export || {}).fit;
      globalThis.CelerisStudioMovie = {mode: 'play'};          // (a movie playing: its own camera - no view kept)
      const d = await run('ligand site');
      return {a, b, c, d, v1, v2, v3, back, fit};""")
    assert got["a"][1] == "ok" and got["a"][3][0] == "view name before-ligand-site.fit" and got["a"][3][1:] == LINES, got["a"]
    assert got["v1"] == ["before-ligand-site.fit"]
    assert got["b"][1] == "ok" and not any(x.startswith("view name") for x in got["b"][3]) and got["v2"] == ["before-ligand-site.fit"]
    assert got["c"][1] == "ok" and got["c"][3][-3:] == ["view before-ligand-site.fit", "view delete before-ligand-site.fit", "export fit true"], got["c"]
    assert got["v3"] == {} and got["back"] == ["before-ligand-site.fit"] and got["fit"] is True
    assert got["d"][1] == "ok" and got["d"][3] == LINES, got["d"]


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_options_and_refusals():
    """contacts false (labels on the H-bonds), coulombic surface, glycans asked for, several ligands (select add), a
    map (its zone about the ligand), a slab where the clip command has no around; refusals: a residue that is no
    ligand, no ligand at all, a bad option; list."""
    got = _node(CTX + """
      const out = {};
      out.nocont = await run('ligand site contacts false');
      out.coul = await run('ligand site surface coulombic');
      await run('ligand site off');
      out.gly = await run('ligand site :NAG glycans true'); out.asked = asked;
      await run('ligand site off');
      out.two = await run('ligand site ligand');
      await run('ligand site off');
      sp.objects.push({type: 'map', visible: true, source: {path: 'm.mrc'}});      // (two ligands and a map: the zone of the first, off again)
      out.two_map = await run('ligand site ligand');
      out.two_off = await run('ligand site off');
      out.two_after = spec();
      sp.objects.pop();
      sp.objects.push({type: 'map', visible: true, source: {path: 'm.mrc'}});
      out.map = await run('ligand site /E:355 within 6');
      out.mapspec = spec();
      out.off = await run('ligand site off');
      out.after = spec();
      sp.objects.pop();
      out.slab = LS.lines([ATP], {within: 5}, ctx, false);
      out.notlig = await run('ligand site /E:47');
      out.bad = await run('ligand site surface glossy');
      out.word = await run('ligand pocket');
      out.list = await run('ligand site list');
      LIGS = [];
      out.none = await run('ligand site');
      out.nonelist = await run('ligand site list');
      return out;""")
    nc = got["nocont"][3]
    assert "hbonds /E:355 to rest distance labels name site_hb" in nc and not any(x.startswith("contacts") for x in nc)
    assert got["coul"][3][-2] == "color sel coulombic"
    assert got["gly"][1] == "ok" and got["asked"] == {"glycans": True} and got["gly"][3][0] == "select /E:400"
    two = got["two"][3]
    assert two[:4] == ["select /E:355", "select add /I:501", 'layer add sel style ball name "ligand site: ligand"', "hbonds sel to rest distance name site_hb"], two
    assert "select subtract /E:355" in two and "select subtract /I:501" in two
    assert "volume #2 zone off" in got["two_off"][3] and got["two_after"]["objects"][1].get("zone") is None, got["two_off"]
    mp = got["map"][3]
    assert "volume #2 zone /E:355 radius 6" in mp and "select within 6" in mp
    assert got["mapspec"]["objects"][1]["zone"] == {"select": "E:355", "radius": 6}
    assert "volume #2 zone off" in got["off"][3] and got["after"]["objects"][1].get("zone") is None
    assert "clip slab thickness 20.6 depth 0" in got["slab"] and not any(x.startswith("clip around") for x in got["slab"])   # (a clip command without around)
    assert got["notlig"][1] == "err" and "names no ligand" in got["notlig"][2] and "ATP /E:355" in got["notlig"][2]
    assert got["bad"][1] == "err" and "surface off, hydrophobicity or coulombic" in got["bad"][2]
    assert got["word"][1] == "err"
    assert got["list"][2] == "2 ligands: ATP /E:355 (31 atoms), GOL /I:501 (6 atoms)"
    assert got["none"][1] == "err" and "no ligand" in got["none"][2]
    assert got["nonelist"][2].startswith("no ligands in the scene")


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_part_coulombic_colour():
    """color <part> coulombic: a colour layer (its residues' formal charges on the cartoon, the potential on a surface
    over them); coulombic <part>: the surface layer with it; viewspec keeps it; conservation still whole models."""
    from celeris import viewspec
    got = _node(CTX + """
      return [await run('color /E:47-60 coulombic'), await run('coulombic /E:70'), await run('color /E conservation'), spec().reps];""")
    assert got[0][1] == "ok" and got[1][1] == "ok" and got[2][1] == "err" and "whole models" in got[2][2]
    assert got[3] == [{"select": "E:47-60", "style": "keep", "color_by": "coulombic"}, {"select": "E:70", "style": "surface"},
                      {"select": "E:70", "style": "keep", "color_by": "coulombic"}]
    sp = viewspec.normalize({"objects": [{"model": {"pdb": "1atp"}}], "reps": got[3]})
    assert sp["reps"] == got[3]


def _chromium():
    from test_studio import _chromium as ok
    return ok()


@pytest.mark.skipif(NODE is None or not _chromium(), reason="needs node, playwright and its Chromium")
def test_ligand_site_in_a_browser(tmp_path):
    """The page: the Selection tab lists the ATP; its button and the typed command log the same lines; the pocket layer
    holds the residues within 5 A of the ATP (numpy); its H-bonds drawn; the Graphics panel shows the slab; one undo
    restores the scene; the logged lines typed one by one give the same scene; off; the coulombic pocket surface."""
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from test_studio import _project
    prj = _project(tmp_path)
    shutil.copy(os.path.join(DATA, "frag_atp_site.pdb"), os.path.join(prj.root, "models", "site.pdb"))
    want, margin = _pocket(5.0)
    assert margin > 0.02 and len(want) > 10                  # (no residue on the edge: the trace's rounding cannot move one)
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    idle = "() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy && window.celerisStudio.scene.model"
    strip = lambda s: {k: v for k, v in s.items() if k not in ("camera", "views")}        # noqa: E731  (views: the camera kept before the site)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1300, "height": 860})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))

            def settle():
                pg.wait_for_timeout(150)
                pg.wait_for_function(idle, timeout=180000)
            run = lambda line: pg.evaluate("l => window.celerisStudio.command(l).then(m => m, e => 'ERR ' + e.message)", line)   # noqa: E731
            spec = lambda: pg.evaluate("() => window.celerisStudio.spec()")         # noqa: E731
            log = lambda cls: pg.evaluate(f"() => [...document.querySelectorAll('#cmdlog .{cls}')].map(x => x.textContent.slice(2))")  # noqa: E731
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/site.pdb")
            settle()
            s0 = strip(spec())
            pg.click('[data-t="sel"]')
            assert pg.evaluate("() => [...document.querySelectorAll('#lslig option')].map(o => o.value)") == ["/E:355"]
            pg.click("#lsgo")
            settle()
            assert log("in")[-1] == "ligand site /E:355 within 5"
            btn = log("tr")
            # (the view before the site kept first: ligand site off goes back to it)
            assert btn[0] == "view name before-ligand-site.fit" and btn[1] == "select /E:355" and btn[-1] == "select clear" and len(btn) == 15, btn
            # centred on the site (numpy's centre of its atoms), then the planes at its extent along the view, 2 A out
            assert btn[8].startswith("view center ") and np.abs(np.array([float(v) for v in btn[8].split()[2].split(",")]) - _centre()).max() < 0.02, (btn[8], _centre())
            assert btn[9:11] == ["clip around sel pad 2", "view sel"], btn
            s1 = strip(spec())
            # the pocket: the residues the page selected within 5 A, the ATP subtracted = numpy's
            pocket = next(e for e in s1["reps"] if e.get("name") == "ligand site: pocket")["select"]
            got = set()
            for it in pocket.split(","):
                c, r = it.strip().split(":")
                a, _, z = r.partition("-")
                got |= {f"{c}:{k}" for k in range(int(a), int(z or a) + 1)}
            assert got == want, (sorted(got ^ want), pocket)
            # the H-bonds and contacts drawn; the Graphics panel shows the slab
            pg.wait_for_function("() => window.celerisStudio.scene.analysis.dashes().length > 0", timeout=60000)
            al = run("analysis list")
            assert "site_hb: hydrogen bonds" in al and "site_ct: contacts" in al, al
            c1, site = s1["clip"], s1["coloring"]["fade"]["select"]
            ext = pg.evaluate("t => window.celerisStudio.scene.clipExtent(t)", site)
            assert c1["mode"] == "planes" and abs(c1["front_a"] - (ext["front"] - 2)) < 0.01 and abs(c1["back_a"] - (ext["back"] + 2)) < 0.01, (c1, ext)
            assert -25 < c1["front_a"] < -8 and 8 < c1["back_a"] < 25, c1            # (about the centre: the site ~ 13 A across)
            pg.click('[data-t="gfx"]')
            pg.wait_for_function("v => document.getElementById('clm') && document.getElementById('clm').value === 'planes' && +document.getElementById('clfn').value === v", arg=c1["front_a"], timeout=20000)
            assert abs(float(pg.input_value("#clbn")) - c1["back_a"]) < 1e-6
            pg.click('[data-t="sel"]')
            # one undo: the scene as before
            run("undo")
            settle()
            assert strip(spec()) == s0
            # typed: the same lines; then each line typed alone: the same scene
            n0 = len(log("tr"))
            assert not run("ligand site /E:355 within 5").startswith("ERR")
            settle()
            assert log("tr")[n0:] == btn
            assert strip(spec()) == s1
            run("undo")
            settle()
            for line in btn:
                assert not str(run(line)).startswith("ERR"), line
                settle()
            assert strip(spec()) == s1
            # off: the preset's layers, analyses, fade and clip gone
            assert not run("ligand site off").startswith("ERR")
            settle()
            s2 = strip(spec())
            assert not s2.get("reps") and not s2.get("analysis") and not s2.get("clip") and not (s2.get("coloring") or {}).get("fade")
            # the pocket's surface by the Coulombic potential: the surface drawn, coloured by the field
            m = run("ligand site surface coulombic")
            assert not m.startswith("ERR"), m
            settle()
            pg.wait_for_function("() => window.celerisStudio.scene.resolved.frame.kind === 'surface'", timeout=120000)
            reps = spec()["reps"]
            assert reps[-1]["color_by"] == "coulombic" and reps[-2]["style"] == "surface" and reps[-2]["transparency"] == 0.55
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_suggestion_recipes_run():
    """Each of the module's suggestion recipes is a command that runs (studiosuggest.js offers them with a ligand)."""
    got = _node(CTX + "const out = []; for (const r of LS.RECIPES) out.push((await run(r.line)).slice(0, 3)); return out;")
    assert got and all(x[1] == "ok" for x in got), got


SENTENCES = {
    "show the ligand site": ["ligand site"],
    "show the binding site of ATP": ["ligand site :ATP"],
    "show the ATP binding pocket within 4 Å with a surface": ["ligand site :ATP within 4 surface hydrophobicity"],
    "show the active site with an electrostatic surface": ["ligand site surface coulombic"],
    "show the binding site of ATP in chain E": ["ligand site /E:ATP"],
    "hide the ligand site": ["ligand site off"],
}


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_sentences():
    """The command line's sentences for the preset (web/studiosentence.js): each translated and run."""
    got = _node(CTX + """
      const S = require(require('path').join(require('path').dirname(process.argv[1]), 'studiosentence.js'));
      const info = {objects: [{type: 'model'}], kinds: new Set(['protein', 'ligand']), chains: ['E', 'I'], selection: false, commands: C.COMMANDS};
      const out = [];
      for (const s of Object.keys(D)) { const p = S.parse(s, info); let r = null;
        if (p.commands) for (const c of p.commands) { const x = await run(c); if (x[1] !== 'ok') r = x[2]; }
        out.push([s, p.commands || p.error, r]); }
      return out;""", SENTENCES)
    bad = [x for x in got if x[1] != SENTENCES[x[0]] or x[2]]
    assert not bad, bad
