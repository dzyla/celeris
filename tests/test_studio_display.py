# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's layered display (viewspec LAYERED_SINCE (12), ChimeraX's model; web/modelview.js display(), modelgeom backboneLeft,
studioscene reps): on BPTI (tests/data/frag_bpti.pdb) in a browser with SwiftShader - residues shown in sticks inside a
cartoon leave it whole (no cut, no caps: its triangles all drawn), their side chains drawn from CA (Arg 17 CA .. NH2,
proline 13 its N, glycine 12 nothing) and tethered where the ribbon is off the C-alpha; a residue with its cartoon hidden
keeps its full backbone and the tube is capped there; an older scene's sticks layer still cuts the cartoon as it did;
the selection is an outline, never a recolour (the selected residue's pixels as unselected, none in an export).
Skipped without playwright and its Chromium."""
import os
import shutil

import pytest

from test_studio import _chromium

DATA = os.path.join(os.path.dirname(__file__), "data", "frag_bpti.pdb")


def _server(tmp_path):
    import socket
    import threading
    import time
    import uvicorn
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"))
    shutil.copy(DATA, os.path.join(prj.root, "models", "bpti.pdb"))
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    return prj, app, srv, th, sock.getsockname()[1]


# per residue of interest: its atoms in capsules (names of either end), whether it is on the ribbon, the tethers
STATE = """(nums) => { const S = window.celerisStudio.scene, m = S.model, T = m.trace, d = m.displayState, R = T.residues;
  const idx = nums.map(k => R.num.findIndex((x, r) => String(x) === String(k)));
  const atoms = {}; for (const k of nums) atoms[k] = [];
  for (let j = 0; j < d.caps.n; j++) for (const a of [d.caps.a0[j], d.caps.a1[j]]) {
    const r = T.res[a], k = nums[idx.indexOf(r)]; if (k != null && !atoms[k].includes(T.name[a])) atoms[k].push(T.name[a]); }
  const tethered = []; for (let j = 0; j < d.caps.n; j++) if (d.caps.part[j] === 5) tethered.push(R.num[T.res[d.caps.a0[j]]]);
  return {layered: d.layered, on: idx.map(r => d.ribShown[r]), atoms, tethered, ribCaps: d.ribCapN, bridges: m.stats.bridges,
          allOn: d.ribShown.every(x => x === 1)}; }"""
# the picture as shown (modelview snapshot: the live frame) at atoms' screen points: [r, g, b] each
PIXELS = """(spec) => { const m = window.celerisStudio.scene.model, T = m.trace, R = T.residues, c = m.snapshot(), x = c.getContext('2d');
  const k = c.width / document.querySelector('canvas[aria-label="Studio scene"]').clientWidth, out = [];
  for (const [num, name] of spec) {
    const a = T.name.findIndex((nm, i) => nm === name && String(R.num[T.res[i]]) === String(num)), p = m.screenOf(a);
    const d = x.getImageData(Math.round(p.x * k), Math.round(p.y * k), 1, 1).data; out.push([d[0], d[1], d[2]]); }
  return out; }"""
GREEN = """() => { const m = window.celerisStudio.scene.model, c = m.snapshot(), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
  let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i + 1] > 150 && d[i + 1] > d[i] + 60 && d[i + 1] > d[i + 2] + 60) n++; return n; }"""


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_studio_layered_display_in_a_browser(tmp_path):
    import base64
    import io
    import numpy as np
    from PIL import Image
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import viewspec, webapp
    prj, app, srv, th, port = _server(tmp_path)
    idle = ("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy"
            " && window.celerisStudio.scene.model && window.celerisStudio.scene.model.residues > 50")
    apply = "async (s) => { await window.celerisStudio.apply(s); }"
    cmd = "async (l) => { try { return await window.celerisStudio.command(l); } catch (e) { return 'ERROR ' + e.message; } }"
    one = [{"model": {"path": "models/bpti.pdb"}, "style": "cartoon"}]
    nums = [12, 13, 17, 30]

    def png(url):
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"), float)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1100, "height": 760})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/bpti.pdb")
            pg.wait_for_function(idle, timeout=120000)
            v = viewspec.SPEC_VERSION
            pg.evaluate(apply, {"version": v, "objects": one, "render_mode": "crisp"})
            base = pg.evaluate(STATE, nums)
            assert base["layered"] and base["allOn"] and base["ribCaps"] == 0
            assert all(base["atoms"][str(k)] == [] for k in nums)                   # (the cartoon alone)
            # the binding site's residues in sticks inside the cartoon (a command, as the panel's button runs it)
            assert not pg.evaluate(cmd, "style /A:12-17 stick").startswith("ERROR")
            s = pg.evaluate(STATE, nums)
            assert s["allOn"] and s["ribCaps"] == 0 and s["bridges"] == 0      # no cut: the ribbon whole through them
            assert sorted(s["atoms"]["17"]) == sorted(["CA", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"])
            assert sorted(s["atoms"]["13"]) == sorted(["N", "CA", "CB", "CG", "CD"]) and s["atoms"]["12"] == []
            assert s["atoms"]["30"] == []
            assert "12" not in [str(x) for x in s["tethered"]]
            # its cartoon hidden as well: the full backbone in sticks, the tube capped either side and bridged into them
            assert not pg.evaluate(cmd, "hide /A:17 cartoons").startswith("ERROR")
            h = pg.evaluate(STATE, nums)
            assert h["on"][2] == 0 and h["ribCaps"] > 0 and h["bridges"] >= 1
            assert {"N", "C", "O", "CA", "NH1"} <= set(h["atoms"]["17"])
            # an older scene (before LAYERED_SINCE): its sticks layer replaced the cartoon there - migrated, drawn as before
            pg.evaluate(apply, {"version": viewspec.LAYERED_SINCE - 1, "objects": one, "render_mode": "crisp", "reps": [{"select": "A:12-17", "style": "sticks"}]})
            o = pg.evaluate(STATE, nums)
            assert pg.evaluate("() => window.celerisStudio.spec().reps") == [{"select": "A:12-17", "style": "sticks", "cartoon": False}]
            assert o["on"][:3] == [0, 0, 0] and o["ribCaps"] > 0 and o["bridges"] >= 1
            assert {"N", "C", "O"} <= set(o["atoms"]["17"]) and {"N", "CA", "C", "O"} <= set(o["atoms"]["12"])
            # a surface layer shown, then hidden on the same residues: no surface at all (it was drawn whole)
            pg.evaluate(apply, {"version": v, "objects": one, "render_mode": "crisp", "reps": [{"select": "A:10-20", "style": "surface"}]})
            pg.wait_for_function("() => window.celerisStudio.scene.resolved.frame.kind === 'surface'", timeout=120000)
            assert pg.evaluate("() => window.celerisStudio.scene.model.mapHidden") is False
            pg.evaluate(apply, {"version": v, "objects": one, "render_mode": "crisp",
                                "reps": [{"select": "A:10-20", "style": "surface"}, {"select": "A:10-20", "surface": False}]})
            assert pg.evaluate("() => window.celerisStudio.scene.model.mapHidden") is True
            # the selection: an outline around it, its colours kept (carbons in the chain's colour); none in an export
            pg.evaluate(apply, {"version": v, "objects": one, "render_mode": "crisp", "reps": [{"select": "A:17", "style": "sticks"}],
                                "camera": {"axis": "z"}})
            pg.evaluate("async () => { window.celerisStudio.scene.focusResidue(window.celerisStudio.scene.model.trace.residues.num.findIndex(x => String(x) === '17'), 16, false); await new Promise(r => setTimeout(r, 400)); }")
            pts = [[17, "CZ"], [17, "CD"], [17, "CB"]]
            before, g0 = pg.evaluate(PIXELS, pts), pg.evaluate(GREEN)
            shot0 = pg.evaluate("async () => await window.celerisStudio.scene.snapshot({scale: 1, width: 420, height: 300})")
            assert pg.evaluate("() => window.celerisStudio.select('A:17')").startswith("1 residue")
            pg.wait_for_timeout(300)
            after, g1 = pg.evaluate(PIXELS, pts), pg.evaluate(GREEN)
            assert pg.evaluate("() => window.celerisStudio.scene.model.stats.selection_outline") > 0
            assert all(max(abs(x - y) for x, y in zip(p0, p1)) <= 6 for p0, p1 in zip(before, after)), (before, after)
            assert g1 > g0 + 20, (g0, g1)                                      # (the outline: green pixels about it)
            shot1 = pg.evaluate("async () => await window.celerisStudio.scene.snapshot({scale: 1, width: 420, height: 300})")
            assert np.abs(png(shot0) - png(shot1)).max() <= 2                  # (an export: no selection drawn)
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)
