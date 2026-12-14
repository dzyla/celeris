# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Copies drawn as instances (web/modelview.js, studio-instancing; the trace's `instances` from celeris/studio.py
copies_trace): the server's moves place every copy where the expanded trace has it; in a browser with SwiftShader a
helical expansion of 1STM's C-alpha model (41 copies) is drawn from one template per set - the picture within a
tolerance of the expanded drawing (window.celerisNoInstances), the same residues picked at the C-alphas of copy 37,
colour by copy, a layer of atoms on one copy (that copy drawn explicitly, the others still instances), the instances in
the occlusion and the path tracer's input (expanded there). Skipped without node / playwright and its Chromium."""
import base64
import gzip
import io
import os
import shutil

import numpy as np
import pytest

from celeris import modelval as mv
from celeris import studio, viewspec

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"

DATA = os.path.join(os.path.dirname(__file__), "data", "studio_sym")
NODE = shutil.which("node")
HELIX = {"group": "C1", "center": [0.0, 0.0, 0.0], "rise": 140.0, "twist": 30.0, "copies": 20}   # (a screw along z: no copy over another)


def _project(tmp_path):
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"), exist_ok=True)
    with gzip.open(os.path.join(DATA, "1stm_ca.cif.gz"), "rb") as fi, open(os.path.join(prj.root, "models", "1stm.cif"), "wb") as fo:
        fo.write(fi.read())
    return prj


def test_instances_place_every_copy(tmp_path):
    """The trace's sets: every copy = the set's first copy moved by its 12 numbers (voxels, within the trace's 0.01
    voxel rounding), residue and atom offsets as in the trace; a moved object (transform) too; none without copies."""
    prj = _project(tmp_path)
    cache = os.path.join(prj.root, studio.CACHE)
    for extra in ({}, {"transform": [0, -1, 0, 5, 1, 0, 0, -3, 0, 0, 1, 2]}):
        r = studio.resolve(prj, {"objects": [dict({"model": {"path": "models/1stm.cif"}, "symmetry": HELIX}, **extra)]}, cache)
        T = r["trace"]
        assert len(T["instances"]) == 1
        g = T["instances"][0]
        assert len(g["copies"]) == 41 and g["natoms"] == 705 and g["nres"] == 705 and g["copies"][0]["dres"] == 0
        X = np.asarray(T["xyz"]).reshape(-1, 3)
        base = X[g["atom0"]:g["atom0"] + g["natoms"]]
        for c in g["copies"]:
            M = np.asarray(c["m"]).reshape(3, 4)
            Y = X[g["atom0"] + c["datom"]:g["atom0"] + c["datom"] + g["natoms"]]
            assert np.abs(base @ M[:, :3].T + M[:, 3] - Y).max() < 0.03
            assert T["residues"]["copy"][g["res0"] + c["dres"]] == g["copies"].index(c) + 1
    # a second object: its sets moved to its place in the joined trace
    r = studio.resolve(prj, {"objects": [{"model": {"path": "models/1stm.cif"}},
                                         {"model": {"path": "models/1stm.cif"}, "assembly": "1"}]}, cache)
    g = r["trace"]["instances"][0]
    assert g["object"] == 1 and g["res0"] == r["ranges"][1]["res0"] and g["atom0"] == r["ranges"][1]["atom0"]
    assert "instances" not in studio.resolve(prj, {"objects": [{"model": {"path": "models/1stm.cif"}}]}, cache)["trace"]


def _chromium():
    from test_studio import _chromium as c
    return c()


SHOT = "async () => await window.celerisStudio.scene.snapshot({scale: 1, width: 640, height: 480})"
STATS = "() => window.celerisStudio.scene.model.stats.instances"
# each C-alpha of the copy's residues: the residue picked at its place on the screen (-1 none)
PICKS = """(chain) => { const m = window.celerisStudio.scene.model, T = m.trace, R = T.residues, out = [];
  const c = document.querySelector('canvas[aria-label="Studio scene"]'), b = c.getBoundingClientRect();   // (screenOf: CSS px in it)
  for (const a of T.ca) { const r = T.res[a]; if (R.chain[r] !== chain) continue; const p = m.screenOf(a);
    if (!p || p.x < 2 || p.y < 2 || p.x > b.width - 2 || p.y > b.height - 2) continue; out.push([r, m.pickAt(b.left + p.x, b.top + p.y)]); }
  return out; }"""


@pytest.mark.skipif(NODE is None or not _chromium(), reason="needs playwright and its Chromium")
def test_instances_in_a_browser(tmp_path):
    import socket
    import threading
    import time
    import uvicorn
    from PIL import Image
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    prj = _project(tmp_path)
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    port = sock.getsockname()[1]
    idle = "() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy && window.celerisStudio.scene.model"
    cmd = "async (l) => { try { return await window.celerisStudio.command(l); } catch (e) { return 'ERROR ' + e.message; } }"
    spec = {"version": viewspec.SPEC_VERSION, "render_mode": "studio",
            "objects": [{"model": {"path": "models/1stm.cif"}, "symmetry": HELIX}]}

    def png(url):
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"), float)
    pages = {}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            errs = []
            for name, off in (("inst", False), ("flat", True)):
                pg = b.new_page(viewport={"width": 1400, "height": 900})
                pg.add_init_script(TRACE_ON_SCREEN)
                pg.on("pageerror", lambda e: errs.append(str(e)))
                pg.add_init_script(f"window.celerisNoInstances = {'true' if off else 'false'}; window.celerisModelLighting = 'on';")
                pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/1stm.cif")
                pg.wait_for_function(idle, timeout=120000)
                pg.evaluate("async (s) => { await window.celerisStudio.apply(s); }", spec)
                pg.wait_for_function(idle + " && window.celerisStudio.scene.model.trace.n_atoms === 41 * 705", timeout=120000)
                pg.evaluate("() => { window.celerisStudio.scene.viewer.view('x'); window.celerisStudio.scene.frame(); }")
                pg.wait_for_timeout(1500)
                pages[name] = pg

            def both(fn, *a):
                return {k: pg.evaluate(fn, *a) for k, pg in pages.items()}

            def compare(tag):
                for pg in pages.values():
                    pg.wait_for_timeout(800)
                s = both(SHOT)
                d = np.abs(png(s["inst"]) - png(s["flat"])).max(2)
                assert d.mean() < 0.6 and (d > 8).mean() < 0.01, (tag, d.mean(), (d > 8).mean())
                return d
            st = both(STATS)
            assert st["inst"]["on"] and st["inst"]["copies"] == 41 and st["inst"]["explicit_triangles"] == 0, st
            assert st["flat"] is None
            compare("cartoon")
            # copy 37 (helical copy numbers: 0, +1, -1, ... ; chain A-37) in the middle of the view: its residues picked alike
            # at their C-alphas
            both("""() => { const m = window.celerisStudio.scene.model, T = m.trace, R = T.residues, c = [0, 0, 0]; let k = 0;
              for (const a of T.ca) if (R.chain[T.res[a]] === 'A-37') { for (let j = 0; j < 3; j++) c[j] += T.xyz[3 * a + j]; k++; }
              m.centreAt(c.map(v => v / k), {span_a: 90, animate: false}); }""")
            for pg in pages.values():
                pg.wait_for_timeout(800)
            pk = both(PICKS, "A-37")
            assert pk["inst"] == pk["flat"] and sum(1 for r, q in pk["inst"] if q == r) >= 20, pk["inst"][:10]
            # colour by copy: per-copy colours from the residue texture
            for k, pg in pages.items():
                assert not pg.evaluate(cmd, "color #1 bycopy").startswith("ERROR")
            compare("bycopy")
            # a layer on one copy: its atoms shown - that copy drawn explicitly, the others still instances
            for k, pg in pages.items():
                assert not pg.evaluate(cmd, "show /A-37:20-30 atoms").startswith("ERROR")
            st = both(STATS)
            assert st["inst"]["copies"] == 40 and st["inst"]["explicit_triangles"] > 0, st
            compare("layer")
            # the path tracer's input: every copy's triangles (instances expanded)
            tr = pages["inst"].evaluate("() => { const m = window.celerisStudio.scene.model; return m.traceInputStats ? m.traceInputStats() : null; }")
            if tr is not None:
                assert tr["instances_expanded"] > 0
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


@pytest.mark.skipif(NODE is None or not _chromium(), reason="needs playwright and its Chromium")
def test_slab_cuts_instances_as_the_expanded_drawing(tmp_path):
    """A slab through the instanced copies (rt-clip's clip: near / far planes, the cut faces - FS_MESH capR - and the
    shadow maps' cutLo): the regular picture (ray tracing off: the on-screen tracer's samples are never in it) within the
    instancing tolerance of the expanded drawing's, both showing the C-alphas inside the slab and none of those outside
    it, and path traced (the tracer takes the copies expanded, clipped by its clipRay) covering the same pixels with the
    same colours."""
    from playwright.sync_api import sync_playwright
    from celeris import render as rd
    prj = _project(tmp_path)
    base = rd.serve(prj.root)
    out = {}
    sp = {"version": viewspec.SPEC_VERSION, "objects": [{"model": {"path": "models/1stm.cif"}, "symmetry": HELIX}],
          "graphics": {"raytrace": "progressive", "rtSamples": 4}, "background": "white",
          "clip": {"mode": "slab", "depth_a": 0, "thick_a": 30}}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            errs = []
            for name, off in (("inst", False), ("flat", True)):
                pg = b.new_page(viewport={"width": 320, "height": 240})
                pg.add_init_script(TRACE_ON_SCREEN)
                pg.set_default_timeout(240000)
                pg.on("pageerror", lambda e: errs.append(str(e)))
                # (model lighting on: a software renderer has it off unless a page opts in, and the shadow maps' cutLo is
                # part of what the slab must cut alike)
                pg.add_init_script(f"window.celerisNoInstances = {'true' if off else 'false'}; window.celerisModelLighting = 'on';")
                pg.goto(rd._page_url(base, prj.root, bare=True))
                pg.evaluate("async s => await window.celerisView.apply(s)", sp)
                # The regular picture with ray tracing off: with it on, a snapshot shows the on-screen tracer's samples
                # once it has drawn enough (fade-in), the regular renderer before - which one depended on how soon the
                # tracer compiled. Drawn until two snapshots in a row are the same picture (settled), then the C-alphas'
                # places on the screen and which of them the slab keeps 4 A inside its planes and 4 A outside them
                # (mv.clipped, the band set narrower / wider for the count and set back).
                out[name] = pg.evaluate("""async () => { const v = window.celerisView, vw = v.viewer, mv = v.model, T = mv.trace;
                  vw.orientation = [0, Math.SQRT1_2, 0, Math.SQRT1_2];
                  vw.setGraphics({raytrace: 'off'});
                  const shot = () => vw.snapshot({background: 'white', scale: 1, supersample: 1});
                  const frame = () => new Promise(r => requestAnimationFrame(() => setTimeout(r, 50)));
                  let raster = shot(), settled = false;
                  for (let i = 0; i < 40 && !settled; i++) { await frame(); const s = shot(); settled = s === raster; raster = s; }
                  const st = mv.state, f0 = st.clip_front_a, b0 = st.clip_back_a, band = mv.clipBand, ca = Array.from(T.ca);
                  const keeps = m => { mv.set({clip_front_a: f0 + m, clip_back_a: b0 - m}); return ca.map(a => mv.clipped(a) ? 0 : 1); };
                  const inner = keeps(4), outer = keeps(-4);
                  mv.set({clip_front_a: f0, clip_back_a: b0});
                  const cv = vw.gl.canvas, R = T.residues;
                  const xy = ca.map(a => { const p = mv.screenOf(a); return [p.x, p.y]; });
                  const copy = ca.map(a => R.copy ? R.copy[T.res[a]] : R.chain[T.res[a]]);
                  vw.setGraphics({raytrace: 'progressive'});
                  const t = await v.snapshotAsync({scale: 1, background: 'white', samples: 4});
                  return {raster, settled, band, inner, outer, xy, copy, css: [cv.clientWidth, cv.clientHeight],
                          traced: t.url, reason: t.reason, done: t.traced, clip: mv.state.clip, inst: mv.stats.instances,
                          tin: mv.traceInputStats()}; }""")
                pg.close()
            b.close()
    finally:
        rd.close()
    assert not errs, errs
    i, f = out["inst"], out["flat"]
    assert i["clip"] == "planes" and i["inst"]["on"] and i["inst"]["copies"] == 41 and f["inst"] is None
    assert i["done"] and f["done"] and not i["reason"], (i["reason"], f["reason"])
    assert i["tin"]["instances_expanded"] > 0 and abs(i["tin"]["triangles"] - f["tin"]["triangles"]) <= 0.002 * f["tin"]["triangles"]
    assert i["settled"] and f["settled"], (i["settled"], f["settled"])
    assert i["band"] == f["band"] == {"hi": 15, "lo": -15}, (i["band"], f["band"])

    def png(url):
        from PIL import Image
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"), float)
    ri, rf = png(i["raster"]), png(f["raster"])
    d = np.abs(ri - rf).max(2)
    assert d.mean() < 1.0 and (d > 8).mean() < 0.02, (d.mean(), (d > 8).mean())
    ki, kf = np.abs(ri - 255).sum(2) > 40, np.abs(rf - 255).sum(2) > 40       # (the ink itself: d is mostly background)
    kiou = (ki & kf).sum() / max(1, (ki | kf).sum())
    assert kiou > 0.9, kiou
    # the slab holds copies, both drawings show them and nothing beyond its planes: the C-alphas 4 A inside it (on the
    # screen, 2 px from its edges) have a drawn pixel within 1 px; those 4 A outside it with no C-alpha the slab could keep
    # within 6 px on the screen have none (SwiftShader, 320 x 240: 1175 C-alphas of 8 copies inside, 97 % drawn, each copy 95 - 98 %; 803
    # outside, none drawn; the regular picture's ink is 0.54 % of its pixels, the traced one's 1.1 %)
    for k, r in (("inst", i), ("flat", f)):
        img = png(r["raster"])
        ink = np.pad(np.abs(img - 255).sum(2) > 40, 1)
        near = np.zeros_like(ink)                              # (a drawn pixel within 1 px)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                near[1:-1, 1:-1] |= ink[dy:dy + ink.shape[0] - 2, dx:dx + ink.shape[1] - 2]
        sx, sy = img.shape[1] / r["css"][0], img.shape[0] / r["css"][1]
        P = np.array([[np.nan if v is None else v for v in q] for q in r["xy"]], float) * [sx, sy]   # (NaN: behind the eye)
        on = np.isfinite(P).all(1) & (P[:, 0] > 2) & (P[:, 1] > 2) & (P[:, 0] < img.shape[1] - 2) & (P[:, 1] < img.shape[0] - 2)
        inner, outer = np.asarray(r["inner"], bool), np.asarray(r["outer"], bool)
        px = np.zeros(len(P), int)
        py = np.zeros(len(P), int)
        px[on], py[on] = P[on, 0].astype(int), P[on, 1].astype(int)
        drawn = near[py + 1, px + 1]
        shown = inner & on
        copies = {r["copy"][j] for j in np.flatnonzero(shown)}
        Q = P[outer & np.isfinite(P).all(1)]                   # (a keepable C-alpha anywhere on or off the picture)
        far = on & ~outer
        far[far] = [np.min(np.hypot(*(Q - P[j]).T)) > 6 * sx if len(Q) else True for j in np.flatnonzero(far)]
        assert len(copies) >= 5 and shown.sum() >= 500, (k, len(copies), shown.sum())
        assert drawn[shown].mean() > 0.9, (k, drawn[shown].mean())
        cp = np.asarray(r["copy"], object)
        per = {c: drawn[shown & (cp == c)].mean() for c in copies if (shown & (cp == c)).sum() >= 20}
        assert len(per) >= 5 and min(per.values()) > 0.8, (k, per)   # (every copy the slab cuts drawn, not the pool)
        assert far.sum() >= 300 and drawn[far].mean() < 0.02, (k, far.sum(), drawn[far].mean())
    ti, tf = png(i["traced"]), png(f["traced"])
    mi, mf = np.abs(ti - 255).sum(2) > 40, np.abs(tf - 255).sum(2) > 40
    iou = (mi & mf).sum() / max(1, (mi | mf).sum())
    assert iou > 0.9, iou
    assert np.abs(ti[mi & mf].mean(0) - tf[mi & mf].mean(0)).max() < 12
