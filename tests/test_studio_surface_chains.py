# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-chain molecular surfaces in the Studio (studio-surf: the model panel's chain rows give each chain's
surface shown / hidden, its colour and its transparency, each a command). Node: `layer chain #N/X surface | transparency
| surfaceColor` set the chain's own layer (keys surface, transparency, surface_color; the layer goes when it holds
nothing); viewspec keeps surface_color. Browser (SwiftShader), a two-chain model (BPTI and a copy 34 A along x as chain
B): one chain's surface see-through while the other stays as opaque as before (per-residue opacity: modelview
surfaceOpacity), a chain's surface hidden, a surface colour of the chain's own (the cartoon keeps its colour), one
transparency for every chain = the one-transparency look of before (no per-residue opacity); each chain-row control logs
its command, and the logged lines on a fresh page give the same scene. Skipped without node / playwright."""
import base64
import io
import json
import os

import pytest

from test_studio import _chromium
from test_studio_panelcmd import IDLE, LOG, SET, SPEC, node
from test_studiocmd import NODE

DATA = os.path.join(os.path.dirname(__file__), "data", "frag_bpti.pdb")


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_layer_chain_surface_commands():
    got = node(r"""
      const sp = {objects: [{type: 'model', style: 'cartoon'}], reps: [], graphics: {}}, c = pageCtx(sp), snaps = [], errs = [];
      for (const l of ['layer chain #1/A surface true', 'layer chain #1/A transparency 0.5', 'layer chain #1/A surfaceColor #FFFFFF',
                       'layer chain #1/A shown false', 'layer chain #1/A shown true', 'layer chain #1/B surface false',
                       'layer chain #1/A surfaceColor none', 'layer chain #1/A transparency 0', 'layer chain #1/A surface default',
                       'layer chain #1/B surface default'])
        { await C.run(l, c); snaps.push(clone(sp.reps)); }
      for (const l of ['layer chain #1/A transparency 2', 'layer chain #1/A surfaceColor nope', 'layer chain #1/A surface maybe'])
        { try { await C.run(l, c); errs.push(''); } catch (e) { errs.push(e.message); } }
      return {snaps, errs};""")
    s = got["snaps"]
    A = {"select": "#1/A", "style": "keep", "name": "chain #1/A"}
    assert s[0] == [dict(A, surface=True)]
    assert s[1] == [dict(A, surface=True, transparency=0.5)]
    assert s[2] == [dict(A, surface=True, transparency=0.5, surface_color="#ffffff")]
    assert s[3][0]["style"] == "hidden" and s[4][0]["style"] == "keep" and s[4][0]["surface"] is True   # (shown keeps the surface keys)
    assert s[5][0] == {"select": "#1/B", "style": "keep", "name": "chain #1/B", "surface": False} and s[5][1]["name"] == "chain #1/A"
    assert "surface_color" not in s[6][1] and "transparency" not in s[7][1]
    assert [e["name"] for e in s[8]] == ["chain #1/B"] and s[9] == []          # (a layer holding nothing goes)
    assert "transparency" in got["errs"][0] and "surfaceColor" in got["errs"][1] and got["errs"][2]


def test_viewspec_keeps_a_layers_surface_colour():
    from celeris import viewspec
    sp = {"version": viewspec.SPEC_VERSION, "objects": [{"model": {"path": "x.pdb"}}],
          "reps": [{"select": "#1/A", "style": "keep", "name": "chain #1/A", "surface": True, "transparency": 0.5, "surface_color": "#FFAA00"}]}
    n = viewspec.normalize(sp)
    assert n["reps"][0]["surface_color"] == "#ffaa00" and n["reps"][0]["transparency"] == 0.5 and viewspec.normalize(n) == n
    with pytest.raises(Exception):
        viewspec.normalize(dict(sp, reps=[{"select": "#1/A", "style": "keep", "surface_color": "orange"}]))


def _two_chains(path):
    """BPTI as chain A and a copy 34 A along x as chain B (atom numbers continued)."""
    out, k = [], 0
    lines = [ln for ln in open(DATA, encoding="utf-8") if ln.startswith(("ATOM", "HETATM"))]
    for ch, dx in (("A", 0.0), ("B", 34.0)):
        for ln in lines:
            k += 1
            x = float(ln[30:38]) + dx
            out.append(f"{ln[:6]}{k:5d}{ln[11:21]}{ch}{ln[22:30]}{x:8.3f}{ln[38:]}")
        out.append("TER\n")
    open(path, "w", encoding="utf-8").write("".join(out) + "END\n")


def _server(tmp_path):
    import socket
    import threading
    import time
    import uvicorn
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"))
    _two_chains(os.path.join(prj.root, "models", "ab.pdb"))
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    return prj, app, srv, th, sock.getsockname()[1]


# the live frame's mean colour at each chain's CA atoms' screen points (3 x 3 px each): under an opaque surface the
# surface's colour, under a see-through one the cartoon's (or the background) shows
PATCH = """() => { const m = window.celerisStudio.scene.model, T = m.trace, R = T.residues, c = m.snapshot(), x = c.getContext('2d');
  const k = c.width / document.querySelector('canvas[aria-label="Studio scene"]').clientWidth, out = {};
  const d = x.getImageData(0, 0, c.width, c.height).data;
  for (const ch of ['A', 'B']) {
    const s = [0, 0, 0]; let w = 0;
    for (let i = 0; i < T.n_atoms; i++) if (T.name[i] === 'CA' && R.chain0[T.res[i]] === ch) {
      const p = m.screenOf(i), px = Math.round(p.x * k), py = Math.round(p.y * k);
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const o = 4 * ((py + dy) * c.width + px + dx); for (let j = 0; j < 3; j++) s[j] += d[o + j]; w++; } }
    out[ch] = s.map(v => v / w); }
  return out; }"""


@pytest.mark.skipif(NODE is None or not _chromium(), reason="needs node, playwright and its Chromium")
def test_per_chain_surfaces_in_a_browser(tmp_path):
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import viewspec, webapp
    shots = os.environ.get("CELERIS_SURF_SHOTS")             # (a folder: the panel and the pictures saved there to look at)
    prj, app, srv, th, port = _server(tmp_path)
    url = f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}"
    apply = "async (s) => { await window.celerisStudio.apply(s); }"
    cmd = "async (l) => { try { return await window.celerisStudio.command(l); } catch (e) { return 'ERROR ' + e.message; } }"
    # (a hidden surface frame - no surface shown - is not coloured by the model: nothing of it is drawn)
    surf = ("() => { const S = window.celerisStudio.scene; return S.resolved && S.resolved.frame && S.resolved.frame.kind === 'surface'"
            " && S.model && (S.model.mapByModelState.on || !!S.resolved.frame.hidden); }")
    v = viewspec.SPEC_VERSION
    model = {"model": {"path": "models/ab.pdb"}, "style": "surface"}
    base = {"version": v, "render_mode": "crisp", "objects": [model], "camera": {"axis": "z"}}
    lay = lambda c, **k: dict({"select": f"#1/{c}", "style": "keep", "name": f"chain #1/{c}"}, **k)       # noqa: E731
    dist = lambda p, q: max(abs(a - b) for a, b in zip(p, q))                                            # noqa: E731

    def show(pg, spec, name=None):
        pg.evaluate(apply, spec)
        pg.wait_for_function(IDLE, timeout=180000)
        pg.wait_for_function(surf, timeout=180000)
        pg.wait_for_timeout(700)                                 # (the colour / opacity volumes: made shortly after)
        if shots and name:
            pg.locator('canvas[aria-label="Studio scene"]').screenshot(path=os.path.join(shots, name + ".png"))
        return pg.evaluate(PATCH)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            # (the patches' colour thresholds below hold for a 600 x 609 px picture, which the page's bar above the view
            # and the suggestion line under the command input leave at this window size; at 1200 x 800 the picture is
            # 85 px lower and chain A's white surface measured 2 below its threshold - on main as well at that size)
            pg, fresh = (b.new_page(viewport={"width": 1200, "height": 885}) for _ in range(2))
            errs = []
            for x in (pg, fresh):
                x.on("pageerror", lambda e: errs.append(str(e)))
                x.goto(url)
                x.wait_for_function("() => window.celerisStudio", timeout=60000)
            p0 = show(pg, base, "opaque")
            assert pg.evaluate("() => window.celerisStudio.scene.model.surfaceOpacityState") is None
            # chain A's surface half see-through, B's as before: A's patch changes, B's stays (per-residue opacity)
            p1 = show(pg, dict(base, reps=[lay("A", transparency=0.5)]), "a_half")
            st = pg.evaluate("() => window.celerisStudio.scene.model.surfaceOpacityState")
            assert st and st["built"] and min(x for x in st["ops"] if x >= 0) == 0.5 and max(st["ops"]) == 1
            assert dist(p1["A"], p0["A"]) > 20, (p0, p1)
            assert dist(p1["B"], p0["B"]) <= 6, (p0, p1)
            # B's surface hidden as well: B's patch is no surface now (the cartoon is not drawn - the model's style is surface)
            p2 = show(pg, dict(base, reps=[lay("A", transparency=0.5), lay("B", surface=False)]), "a_half_b_hidden")
            assert dist(p2["B"], p0["B"]) > 20 and dist(p2["A"], p1["A"]) <= 8, (p0, p1, p2)
            # one transparency for every chain: the one-transparency look (no per-residue volume)
            show(pg, dict(base, reps=[lay("A", transparency=0.5), lay("B", transparency=0.5)]))
            assert pg.evaluate("() => window.celerisStudio.scene.model.surfaceOpacityState") is None
            assert pg.evaluate("() => window.celerisStudio.scene.model.state.surface") == "transparent"
            # a cartoon model with chain A's surface alone in white over it: A's patch whiter, B (cartoon, no surface) kept
            cart = dict(base, objects=[dict(model, style="cartoon")])
            c0 = show(pg, dict(cart, reps=[lay("A", surface=True)]), "cartoon_a_surface")
            c1 = show(pg, dict(cart, reps=[lay("A", surface=True, surface_color="#ffffff")]), "cartoon_a_white_surface")
            assert sum(c1["A"]) > sum(c0["A"]) + 60 and dist(c1["B"], c0["B"]) <= 6, (c0, c1)
            c2 = show(pg, dict(cart, reps=[lay("A", surface=True, surface_color="#ffffff", transparency=0.6)]), "cartoon_a_white_glass")
            assert dist(c2["A"], c1["A"]) > 15, (c1, c2)
            # the chain rows: each control logs its command; the lines on a fresh page give the same scene
            show(pg, cart)
            pg.evaluate("() => document.querySelector('#objs li[data-i=\"0\"]').click()")
            pg.wait_for_function("() => document.querySelector('.stchains tr[data-chsurf=\"A\"]')", timeout=30000)
            if shots:
                pg.locator("#objset").screenshot(path=os.path.join(shots, "panel.png"))
            row = lambda c, el: f'.stchains tr[data-chsurf="{c}"] {el}'                              # noqa: E731
            steps = [("surface shown", row("A", "[data-chsv]"), True, ["layer chain #1/A surface true"]),
                     ("surface colour", row("A", "[data-chsc]"), "#ff8800", ["layer chain #1/A surfaceColor #ff8800"]),
                     ("transparency", row("A", "[data-chst]"), "0.45", ["layer chain #1/A transparency 0.45"]),
                     ("B's surface", row("B", "[data-chsv]"), True, ["layer chain #1/B surface true"]),
                     ("B's surface off", row("B", "[data-chsv]"), False, ["layer chain #1/B surface false"])]
            for what, sel, val, want in steps:
                before, n0 = pg.evaluate(SPEC), len(pg.evaluate(LOG))
                pg.evaluate(f"([a, b]) => ({SET})(a, b)", [sel, val])
                pg.wait_for_timeout(200)
                pg.wait_for_function(IDLE, timeout=180000)
                after, lines = pg.evaluate(SPEC), pg.evaluate(LOG)[n0:]
                assert lines == want, (what, lines)
                fresh.evaluate(apply, before)
                fresh.wait_for_function(IDLE, timeout=180000)
                for line in lines:
                    r = fresh.evaluate(cmd, line)
                    assert not str(r).startswith("ERROR"), (what, line, r)
                fresh.wait_for_function(IDLE, timeout=180000)
                again = fresh.evaluate(SPEC)
                for sp in (after, again):
                    sp.pop("export", None)
                assert again == after, (what, json.dumps(again)[:2000], json.dumps(after)[:2000])
            # the surface colour back to the chain's: the ↺ button
            n0 = len(pg.evaluate(LOG))
            pg.evaluate("(s) => document.querySelector(s).click()", row("A", "[data-chsx]"))
            pg.wait_for_function(IDLE, timeout=180000)
            assert pg.evaluate(LOG)[n0:] == ["layer chain #1/A surfaceColor none"]
            assert "surface_color" not in [e for e in pg.evaluate("() => window.celerisStudio.spec().reps") if e.get("name") == "chain #1/A"][0]
            if shots:
                pg.wait_for_timeout(600)
                pg.locator("#objset").screenshot(path=os.path.join(shots, "panel_after.png"))
                shot = pg.evaluate("async () => await window.celerisStudio.scene.snapshot({scale: 1, width: 900, height: 600})")
                open(os.path.join(shots, "export.png"), "wb").write(base64.b64decode(shot.split(",", 1)[1]))
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)
